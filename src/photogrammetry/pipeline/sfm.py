"""Finds how the photos fit together, using COLMAP.

Runs as its own program (python -m photogrammetry.pipeline.sfm job.json) so it
can be stopped, and so a failure in it can't take the app down. It writes
model.npz: cameras and tie points in an arbitrary frame.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path

import numpy as np

BATCH = 8


def say(fraction: float, message: str) -> None:
    print(f"@@ {fraction:.4f} {message}", flush=True)


say_overall = say


# Our own build: COLMAP 4.2.1 with cusift for finding and matching features, and no SiftGPU.
GPU_COLMAP = "tools/colmap-cusift/bin/colmap.exe"
# cusift keeps about a fifth more keypoints than the number asked for, compared with what
# the setting was tuned on, so it is asked for fewer. Measured on P1 photos at half size.
CUSIFT_KEYPOINTS = 0.83


def _tool(variable: str) -> Path | None:
    named = os.environ.get(variable)
    path = Path(named) if named is not None else Path(__file__).resolve().parents[3] / GPU_COLMAP
    return path if path.is_file() else None


def gpu_colmap() -> Path | None:
    """The CUDA build of COLMAP, if it has been put in the tools folder."""
    return _tool("PHOTOGRAMMETRY_COLMAP")


def placing_colmap() -> Path | None:
    """The build that places photos on the graphics card. Normally the same program."""
    return _tool("PHOTOGRAMMETRY_PLACING")


# (what the program prints, what to call it, whether it counts solver rounds)
PLACING_PARTS = (("Running rotation averaging", "working out the camera angles", False),
                 ("Running track establishment", "linking the matches", False),
                 ("Running global positioning", "positioning the cameras", True),
                 ("Running iterative bundle adjustment", "adjusting everything together", True))


def place_gpu(pycolmap, program: Path, database, root, sparse, part=None) -> dict:
    """Place all the photos together on the graphics card."""
    run_colmap(program, [
        "global_mapper", "--log_target", "stderr", "--database_path", database,
        "--log_level", 2,  # makes the solver print each round
        "--image_path", root, "--output_path", sparse,
        "--GlobalMapper.gp_use_gpu", 1, "--GlobalMapper.ba_ceres_use_gpu", 1,
        # The app's own optimize refines everything again afterwards, so placing does one
        # adjustment round and adds no points of its own.
        "--GlobalMapper.ba_num_iterations", 1, "--GlobalMapper.skip_retriangulation", 1,
        # That round gains most in its first steps, and can creep on for 200.
        "--GlobalMapper.ba_ceres_max_num_iterations", 50],
        lambda i, n: None, placing_follower(part or (lambda *a: None)))
    return {int(p.parent.name): pycolmap.Reconstruction(str(p.parent))
            for p in Path(sparse).glob("*/images.bin")}


# One row of the solver's progress table: round, cost, change in cost, ...
SOLVER_ROUND = re.compile(r"\s*(\d+)\s+\d\.\d+e[+-]\d+\s+-?\d\.\d+e[+-]\d+\s")


def placing_follower(part):
    """Turns what the placing program prints into part(number, of, name, round)."""
    now = []

    def heard(line: str) -> None:
        for number, (marker, name, rounds) in enumerate(PLACING_PARTS, 1):
            if marker in line:
                now[:] = [number, len(PLACING_PARTS), name, rounds]
                part(number, len(PLACING_PARTS), name, 0 if rounds else None)
                return
        if now and now[3] and (row := SOLVER_ROUND.match(line)):
            part(*now[:3], int(row[1]))

    return heard


def run_colmap(program: Path, arguments: list, step, heard=None) -> None:
    """Run one COLMAP command, passing each "[i/N]" it prints to step(i, N)."""
    process = subprocess.Popen([str(program), *map(str, arguments)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                               errors="replace",
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for line in process.stdout:
        sys.stderr.write(line)  # kept in the log
        if heard:
            heard(line)
        counted = re.search(r"\[(\d+)/(\d+)\]", line)
        if counted:
            step(int(counted[1]), int(counted[2]))
    if process.wait():
        raise RuntimeError(f"COLMAP stopped with code {process.returncode}")


def extraction_settings(job) -> tuple[int, int]:
    """(longest side to search, first octave). Doubling is done by SIFT itself."""
    size, upscale = job["feature_size"], job["upscale"]
    return (size // 2, -1) if upscale else (size, 0)


# Two finders at once are much quicker up to this size, as most of the time goes on reading
# the photos. Above it they don't both fit on an 8 GB card and run far slower.
TWO_AT_ONCE_SIZE = 4096
TWO_AT_ONCE_PHOTOS = 50


def find_features_gpu(program, job, work, database, two=True) -> None:
    images, size = job["images"], extraction_settings(job)
    two = two and size[1] == 0 and size[0] <= TWO_AT_ONCE_SIZE
    before = 0
    for group, lens in enumerate(job["lenses"]):
        names = [x["name"] for x in images if x["group"] == group]
        if not names:
            continue
        split = two and len(names) >= TWO_AT_ONCE_PHOTOS
        half = (len(names) + 1) // 2 if split else len(names)
        shares = [(names[:half], database, work / "images.txt")]
        if split:
            part = work / "part.db"
            part.unlink(missing_ok=True)
            shares.append((names[half:], part, work / "images2.txt"))
        found, failed = [0] * len(shares), []

        def extract(k, names, into, listing, before=before):
            listing.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")

            def step(i, _):
                found[k] = i
                done = before + sum(found)
                say(0.35 * done / len(images),
                    f"Finding features on the GPU: {done} of {len(images)} photos")

            try:
                run_colmap(program, [
                    "feature_extractor", "--database_path", into, "--image_path", job["root"],
                    "--image_list_path", listing, "--ImageReader.single_camera", 1,
                    "--ImageReader.camera_model", "OPENCV",
                    "--ImageReader.camera_params", ",".join(f"{v:.6f}" for v in lens),
                    "--FeatureExtraction.max_image_size", size[0],
                    "--SiftExtraction.first_octave", size[1],
                    "--FeatureExtraction.type", "CUSIFT",
                    "--SiftExtraction.max_num_features",
                    round(job["keypoints"] * CUSIFT_KEYPOINTS)], step)
            except (OSError, RuntimeError) as error:
                failed.append(error)

        threads = [threading.Thread(target=extract, args=(k, *share), daemon=True)
                   for k, share in enumerate(shares)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failed and split:
            note(f"Finding features two at a time failed, doing one at a time: {failed[0]}")
            database.unlink(missing_ok=True)
            return find_features_gpu(program, job, work, database, two=False)
        if failed:
            raise failed[0]
        if split:
            append_photos(database, part)
            part.unlink(missing_ok=True)
        before += len(names)


def append_photos(database: Path, part: Path) -> None:
    """Add the photos of a second feature database after those of the first, numbered as if
    one run had done them all. Both were made with the same single camera."""
    with closing(sqlite3.connect(database)) as db:
        db.execute("attach database ? as part", (str(part),))
        camera, = db.execute("select camera_id from images order by image_id desc").fetchone()
        rig, = db.execute("select rig_id from frames order by frame_id desc").fetchone()
        last = lambda table, key: db.execute(f"select max({key}) from main.{table}").fetchone()[0] or 0
        image, frame = last("images", "image_id"), last("frames", "frame_id")
        prior = last("pose_priors", "pose_prior_id")
        with db:
            db.execute("insert into images select image_id + ?, name, ? from part.images",
                       (image, camera))
            db.execute("insert into frames select frame_id + ?, ? from part.frames", (frame, rig))
            db.execute("insert into frame_data select frame_id + ?, data_id + ?, ?, sensor_type "
                       "from part.frame_data", (frame, image, camera))
            db.execute("insert into pose_priors select pose_prior_id + ?, corr_data_id + ?, ?, "
                       "corr_sensor_type, position, position_covariance, gravity, "
                       "coordinate_system from part.pose_priors", (prior, image, camera))
            db.execute("insert into keypoints select image_id + ?, rows, cols, data "
                       "from part.keypoints", (image,))
            db.execute("insert into descriptors select image_id + ?, type, rows, cols, data "
                       "from part.descriptors", (image,))


def find_features_cpu(pycolmap, job, database) -> None:
    images = job["images"]
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size, extraction.sift.first_octave = extraction_settings(job)
    extraction.sift.max_num_features = job["keypoints"]
    # Each thread holds a whole image in memory, roughly 80 bytes a pixel.
    megapixels = (job["feature_size"] ** 2 * 0.67) / 1e6
    extraction.num_threads = int(max(1, min(8, 14000 // (80 * megapixels))))
    done = 0
    say(0.0, f"Finding features: 0 of {len(images)} photos")
    for group, lens in enumerate(job["lenses"]):
        names = [x["name"] for x in images if x["group"] == group]
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "OPENCV"
        reader.camera_params = ",".join(f"{v:.6f}" for v in lens)
        for start in range(0, len(names), BATCH):
            batch = names[start:start + BATCH]
            pycolmap.extract_features(database, job["root"], batch, pycolmap.CameraMode.SINGLE,
                                      reader, extraction, pycolmap.Device.cpu)
            if start == 0:  # later batches join the same camera
                with pycolmap.Database.open(database) as db:
                    reader.existing_camera_id = db.read_image_with_name(batch[0]).camera_id
            done += len(batch)
            say(0.35 * done / len(images), f"Finding features: {done} of {len(images)} photos")


def match_pairs(pycolmap, program, job, work, database, pairs, progress) -> None:
    """Compare the given pairs, a few hundred at a time. progress(done) follows along."""
    size = 500 if program else 100
    for start in range(0, len(pairs), size):
        listing = work / "pairs.txt"
        listing.write_text("".join(f"{a} {b}\n" for a, b in pairs[start:start + size]),
                           encoding="utf-8")
        if program:
            run_colmap(program, [
                "matches_importer", "--database_path", database, "--match_list_path", listing,
                "--match_type", "pairs", "--FeatureMatching.type", "CUSIFT_GEMM",
                "--FeatureMatching.guided_matching", int(job["verified"]),
                "--FeatureMatching.max_num_matches", min(32768, 2 * job["keypoints"])],
                lambda i, n: None)
        else:
            matching = pycolmap.FeatureMatchingOptions()
            matching.guided_matching = job["verified"]
            matching.max_num_matches = max(32768, job["keypoints"])
            pairing = pycolmap.ImportedPairingOptions()
            pairing.match_list_path = listing
            pycolmap.match_image_pairs(database, matching, pairing, device=pycolmap.Device.cpu)
        progress(min(start + size, len(pairs)))


def note(message: str) -> None:
    """A line for the detailed log: everything printed here is copied into it."""
    print(message, file=sys.stderr, flush=True)


def main(job_file: str) -> None:
    import pycolmap

    pycolmap.logging.logtostderr = True  # COLMAP then says what it is doing
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    work = Path(job_file).parent
    database, sparse = work / "database.db", work / "sparse"
    if job.get("mode") == "rematch":
        match_again(pycolmap, job, work, database)
        return
    shutil.rmtree(work / "sparse_rematch", ignore_errors=True)
    database.unlink(missing_ok=True)
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)
    root, images, pairs = job["root"], job["images"], job["pairs"]

    program = gpu_colmap()
    note(f"Photos: {len(images)}. Pairs to compare: {len(pairs)}. Lenses: {len(job['lenses'])}.")
    for key in ("method", "feature_size", "upscale", "keypoints", "verified", "rematch"):
        note(f"{key.replace('_', ' ').capitalize():14} = <{job.get(key)}>")
    note(f"GPS positions  = <{len(job.get('positions') or ())}>")
    note(f"Features and matching on = <{program if program else 'the processor'}>")
    if program:
        try:
            say(0.0, "Starting the GPU")
            find_features_gpu(program, job, work, database)
            match_pairs(pycolmap, program, job, work, database, pairs, lambda done: say(
                0.35 + 0.35 * done / len(pairs),
                f"Matching photos on the GPU: {done} of {len(pairs)} pairs"))
        except (OSError, RuntimeError) as error:  # fall back to the processor
            print(f"GPU matching failed, using the processor: {error}", file=sys.stderr)
            database.unlink(missing_ok=True)
            program = None
    if not program:
        find_features_cpu(pycolmap, job, database)
        match_pairs(pycolmap, None, job, work, database, pairs, lambda done: say(
            0.35 + 0.35 * done / len(pairs), f"Matching photos: {done} of {len(pairs)} pairs"))

    if job.get("positions"):
        write_positions(pycolmap, database, job["positions"])
    best = place(pycolmap, job, database, root, sparse)
    best = rematch(pycolmap, program, job, work, database, root, best)

    say(0.99, "Saving the alignment")
    # Cancel stops this program outright, so the file is written whole and then swapped in.
    save(best, work / "model.new.npz", images)
    (work / "model.new.npz").replace(work / "model.npz")


def write_positions(pycolmap, database, positions: dict) -> None:
    """Give the placement each photo's GPS position, in place of any read from the files."""
    with pycolmap.Database.open(database) as db:
        db.clear_pose_priors()
        for image in db.read_all_images():
            if image.name in positions:
                prior = pycolmap.PosePrior()
                prior.corr_data_id = image.data_id
                prior.position = np.array(positions[image.name])
                prior.position_covariance = np.diag([0.5, 0.5, 0.75]) ** 2
                prior.coordinate_system = pycolmap.PosePriorCoordinateSystem.CARTESIAN
                db.write_pose_prior(prior)


def cap_matches(database: Path, out: Path, cap: int) -> tuple[int, int]:
    """A copy of the database with at most cap matches a pair, and the counts before and
    after. Linking matches into tie points takes far longer the more there are. Those kept
    join the earliest-numbered points, so neighbouring pairs keep the same ones."""
    out.unlink(missing_ok=True)
    before = after = 0
    with closing(sqlite3.connect(database)) as source, closing(sqlite3.connect(out)) as db:
        source.backup(db)
        found = db.execute("select pair_id, rows from two_view_geometries where rows > 0")
        for pair, rows in found.fetchall():
            before, after = before + rows, after + min(rows, cap)
            if rows <= cap:
                continue
            data, = db.execute("select data from two_view_geometries where pair_id = ?",
                               (pair,)).fetchone()
            matches = np.frombuffer(data, "<u4").reshape(rows, 2)
            keep = np.sort(np.argsort(matches.max(1), kind="stable")[:cap])
            db.execute("update two_view_geometries set rows = ?, data = ? where pair_id = ?",
                       (cap, matches[keep].tobytes(), pair))
        db.commit()
    return before, after


def place(pycolmap, job, database, root, sparse, say=say):
    """Work out where the photos were taken from."""
    images = job["images"]
    models = {}
    if job["method"] != "alternative":
        started = time.monotonic()
        options = job.get("options", {})
        program = placing_colmap() if options.get("gpu_placing") else None
        used = database
        if options.get("match_cap_mode") == "custom":
            say(0.70, "Trimming the matches before placing")
            used = Path(database).with_name("placing.db")
            before, after = cap_matches(database, used, options["match_cap"])
            note(f"Matches per pair = <{options['match_cap']}>: placing with {after} "
                 f"of {before} matches.")
        if program:
            say(0.70, "Placing the photos on the graphics card")
            try:
                models = place_gpu(
                    pycolmap, program, used, root, sparse, lambda i, n, name, turn: say(
                        0.70, f"Placing the photos on the graphics card, part {i} of {n}: {name}"
                        + ("" if turn is None else f", round {turn}")))
            except (OSError, RuntimeError) as error:
                note(f"Placing on the graphics card failed, using the processor: {error}")
                shutil.rmtree(sparse, ignore_errors=True)
                Path(sparse).mkdir(parents=True)
        if not models:
            say(0.70, "Placing the photos (this step has no counter)")
            models = pycolmap.global_mapping(used, root, sparse)
        if used != database:
            used.unlink(missing_ok=True)
        note(f"Placing all at once took {time.monotonic() - started:.1f} seconds.")
    best = max(models.values(), key=lambda m: m.num_reg_images(), default=None)
    if best is None or best.num_reg_images() < 0.8 * len(images):
        say(0.72, "Placing the photos one at a time")
        placed = [0]

        def another():
            placed[0] += 1
            say(0.72 + 0.27 * min(placed[0] / len(images), 1),
                f"Placing photos: {placed[0]} of {len(images)}")

        options = pycolmap.IncrementalPipelineOptions()
        if job.get("positions"):  # Alternative: keep each photo near where GPS says it was
            options.use_prior_position = True
            options.use_robust_loss_on_prior_position = True
        more = pycolmap.incremental_mapping(database, root, sparse, options,
                                            next_image_callback=another)
        other = max(more.values(), key=lambda m: m.num_reg_images(), default=None)
        if other is not None and (best is None or other.num_reg_images() > best.num_reg_images()):
            best = other
    if best is None or best.num_reg_images() < 3:
        raise RuntimeError("The photos could not be tied together. Check that they overlap.")
    note(f"Placed {best.num_reg_images()} of {len(images)} photos, "
         f"{best.num_points3D()} tie points.")
    return best


def saved_models(pycolmap, work: Path, job):
    """The placed cameras of the last calibration or re-match."""
    best = None
    for folder in ("sparse", "sparse_again", "sparse_rematch"):
        for found in (work / folder).glob("**/images.bin"):
            model = pycolmap.Reconstruction(found.parent)
            score = (model.num_reg_images(), found.stat().st_mtime)
            if best is None or score > best[0]:
                best = score, model
    if best is None:
        raise RuntimeError("The last calibration's cameras are gone. Run Calibration again.")
    return best[1]


def match_again(pycolmap, job, work: Path, database: Path) -> None:
    """Compare more pairs from where the cameras are now known to be, and keep the cameras."""
    say(0.0, "Reading the calibrated cameras")
    model = saved_models(pycolmap, work, job)
    pairs = sorted(set(extra_pairs(model, job)) | {tuple(sorted(p)) for p in job["more_pairs"]})
    program = gpu_colmap()
    # Comparing with the geometry as a guide finds matches the first pass missed.
    job = dict(job, verified=True)

    def report(done):
        say(0.05 + 0.6 * done / max(len(pairs), 1), f"Re-matching photos: {done} of {len(pairs)} pairs")

    if pairs:
        try:
            match_pairs(pycolmap, program, job, work, database, pairs, report)
        except (OSError, RuntimeError) as error:
            if not program:
                raise
            print(f"GPU matching failed, using the processor: {error}", file=sys.stderr)
            match_pairs(pycolmap, None, job, work, database, pairs, report)
    say(0.68, "Placing the new tie points")
    out = work / "sparse_rematch.new"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    again = pycolmap.triangulate_points(model, database, job["root"], out, clear_points=True)
    say(0.97, "Saving the alignment")
    save(again, work / "model.new.npz", job["images"])
    again.write(out)
    shutil.rmtree(work / "sparse_rematch", ignore_errors=True)
    out.replace(work / "sparse_rematch")
    (work / "model.new.npz").replace(work / "model.npz")


def extra_pairs(model, job) -> list[tuple[str, str]]:
    """Pairs worth comparing now that most photos are placed."""
    names = [x["name"] for x in job["images"]]
    done = {frozenset(p) for p in job["pairs"]}
    placed, centres = [], []
    for i in model.reg_image_ids():
        image = model.image(i)
        pose = image.cam_from_world()
        placed.append(image.name)
        centres.append(-pose.rotation.matrix().T @ pose.translation)
    wanted = set()
    centres = np.array(centres)
    for name, centre in zip(placed, centres):
        for j in np.argsort(np.linalg.norm(centres - centre, axis=1))[1:41]:
            wanted.add(frozenset((name, placed[j])))
    # A photo that found no place is compared with the ones taken around it.
    for k, name in enumerate(names):
        if name not in placed:
            wanted |= {frozenset((name, other)) for other in names[max(k - 15, 0):k + 16]
                       if other != name}
    return sorted(tuple(sorted(p)) for p in wanted - done)


def rematch(pycolmap, program, job, work, database, root, best):
    choice = job.get("rematch", False)
    if choice == "auto":  # only worth the time when something was left out
        choice = best.num_reg_images() < len(job["images"])
    pairs = extra_pairs(best, job) if choice else []
    if not pairs:
        return best
    match_pairs(pycolmap, program, job, work, database, pairs, lambda done: say(
        0.93 + 0.02 * done / len(pairs), f"Rematching: {done} of {len(pairs)} pairs"))
    sparse = work / "sparse_again"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir()
    say(0.96, "Placing the photos again")
    again = place(pycolmap, job, database, root, sparse,
                  lambda _, message: say_overall(0.96, message))
    score = lambda m: (m.num_reg_images(), m.num_points3D())
    return again if score(again) > score(best) else best


def save(model, path: Path, images: list[dict]) -> None:
    by_name = {x["name"]: x for x in images}
    registered = [model.image(i) for i in model.reg_image_ids()]
    index = {image.image_id: i for i, image in enumerate(registered)}
    R, C, group, names = [], [], [], []
    lenses: dict[int, np.ndarray] = {}
    for image in registered:
        pose = image.cam_from_world()
        rotation = pose.rotation.matrix()
        R.append(rotation)
        C.append(-rotation.T @ pose.translation)
        g = by_name[image.name]["group"]
        group.append(g)
        names.append(image.name)
        lenses[g] = np.array(model.camera(image.camera_id).params)

    X, colour, obs_cam, obs_point, obs_xy = [], [], [], [], []
    keypoints = {image.image_id: [p.xy for p in image.points2D] for image in registered}
    for point in model.points3D.values():
        seen = [(index[e.image_id], keypoints[e.image_id][e.point2D_idx])
                for e in point.track.elements if e.image_id in index]
        if len(seen) < 2:
            continue
        for cam, xy in seen:
            obs_cam.append(cam)
            obs_point.append(len(X))
            obs_xy.append(xy)
        X.append(point.xyz)
        colour.append(point.color)

    used = sorted(lenses)
    np.savez_compressed(
        path, names=np.array(names), R=np.array(R), C=np.array(C),
        group=np.array([used.index(g) for g in group]), lens=np.array([lenses[g] for g in used]),
        X=np.array(X), colour=np.array(colour, np.uint8), obs_cam=np.array(obs_cam),
        obs_point=np.array(obs_point), obs_xy=np.array(obs_xy))


if __name__ == "__main__":
    main(sys.argv[1])

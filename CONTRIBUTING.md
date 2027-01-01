# Contributing to OrthoCraft

Thank you for wanting to help. OrthoCraft is a small project, so a focused fix or a clear bug
report makes a real difference.

## What gets taken

- **Faults and bugs** you have seen happen: crashes, wrong numbers, broken exports, confusing
  screens.
- **Things agreed on first:** new features, new processing steps, prompts and other larger
  changes. Open an issue and wait for a yes before you write the code.
- **Accuracy and speed improvements** that you measured before and after.
- **Documentation fixes** where the words are wrong or missing.

## What doesn't get taken

- **Faults found only by reading the code.** Show that it happens: the steps, the input and
  what you got. Code that looks wrong is often there for a reason.
- **Speed-ups nobody would notice.** A few percent on a short step is not worth the risk of
  changing results that have been checked against survey points.
- **Badges, listings and links** to other sites, products or directories. They add upkeep and
  nothing to the maps.
- **Ready-made styles, themes and prompt collections.** The app keeps one look, and nobody can
  test a pile of presets.
- **Large rewrites, reformatting or renaming** that nobody asked for. They are hard to review.
- **New dependencies** that were not agreed on first, especially ones whose license limits
  how the app can be used or shared.

## Reporting a bug

Include:

- what you did, what you expected and what happened
- the app version or commit, your Windows version and your graphics card
- the log or the error message
- for accuracy problems, the quality report

Do not post client data, private photos or exact site locations. Crop or rename what you share.

## How to send a change

1. **One thing per pull request.** Two fixes are two pull requests.
2. **Start from the latest `master`.**
3. **Run the tests:**

       .\.conda\python.exe -m pytest

4. **Say what you ran and what you didn't.** For example: "Tests pass. Tried on one flight of
   200 photos. Not tried with obliques."
5. **Say what you compared against.** If you checked the result in another program, free or
   paid, name it and say what differed.
6. **For anything that changes a map or a point cloud,** include before and after pictures or
   check point numbers.

## AI help

AI help is fine. The report and the pull request should still be yours: read the change,
understand it, run it, and describe it in your own words. Don't send claims you haven't checked.

## License

OrthoCraft is licensed under Apache 2.0 or MIT, at the user's choice. By sending a change you
agree that it is licensed the same way, and that you have the right to send it. Don't copy
code, data or images from other programs unless their license allows it, and say where they
came from.

## Being decent

Be polite and patient. Not every change will be taken, and that is not a judgement of you.

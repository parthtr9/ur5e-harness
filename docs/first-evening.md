# The first evening, 23 December 2026

Kept from the first version of the README. What came after is in the [README](../README.md).

On the evening of 23 December 2026 this went from two uncalibrated arms to both arms building a six-brick LEGO
pyramid together, in about five and a half hours. No arm motion was taught or demonstrated for the tasks. The basic
`urcell` layer (connection, speed caps, table clearance, saved poses) existed before that evening; the rest was written during it.

| Who | What they did on 23 December |
|---|---|
| **Claude** | Chose the order of work. Wrote the calibration, picking, handover, collision and building code. Suggested the pyramid. Chose brick positions. Read pictures and logs after each run, found causes and fixed them. |
| **`urcell`** | Found bricks and studs, planned paths, kept the arms apart, controlled the force, checked each brick, saved progress and resumed after a broken connection. |
| **Person** | Set goals. Said go before new kinds of motion. Held the e-stop. Placed and moved bricks. Switched pendants to Remote, fixed cables, tightened the cameras. Pointed out jerky or wasteful motion. |

Two examples of the loop closing:

- **Loose cameras.** Predicted stud positions were 2 to 5 mm off at some wrist angles. Claude noticed that the
  gripper, which should be fixed in the wrist camera's view, moved by up to 6 pixels, and concluded that the camera was
  loose. The person tightened it, Claude recalibrated, and the shift dropped below 1 pixel.
- **A failure the rehearsal missed.** The first two-arm run stopped after 5 seconds because the real arm was a few
  millimetres off the model. Claude gave the stand-in arms the same error, saw the rehearsal fail the same way,
  fixed the code, and rehearsed again.

## Results

All on the real arms. Times are from the run logs.

| Task | Result |
|---|---|
| Self-calibration, left | 34 pictures, no hand guiding; points on the table within 1.3 mm (95%) |
| Self-calibration, right | within 2.1 mm (95%); the two arms agreed within 1.6 mm |
| Pick up a 192 mm brick | worked with each arm |
| Collision guard | two arms approaching at 0.08 rad/s came to rest 15.6 cm apart (set to stop at 15; simulation said 15.3) |
| Handover, right to left | worked; then twice in a row at 1.0 rad/s, about 75 s each |
| Handover, left to right | **failed** the one time it was tried: the brick was crooked in the hand and fell |
| Pyramid, left arm alone | built over several interrupted runs, then in one run: 6 of 6 bricks in 156 s |
| Pyramid, both arms at 0.5 rad/s | 6 of 6 bricks in 166 s, each within 0.2 mm of fully on, no collision |
| Pyramid, both arms at 1.0 rad/s | **stopped at brick 4** with 3 on: the brick had not caught the studs and was pushed aside |

The two-arm pyramid was tried five times and finished once. The other four stopped by themselves:

| Try | Bricks on | Why it stopped |
|---|---|---|
| 1 | 0 | a camera pose was just below the table clearance |
| 2 | 5 | the left arm's force sensor offset looked like a collision |
| 3 | 0 | a lamp reflection hid the end of a brick |
| 4 | **6** | finished |
| 5 (full speed) | 3 | brick 4 was not on its studs when the hand let go |

Each cause was changed in the code before the next try. The fix for try 5 has only been rehearsed.

**Added early on 24 December, rehearsed only:** designs with several colours, turned bricks and 2x2s, and loose bricks lying at any
angle. A mixed 10-brick design finished in rehearsal, using brick positions from a photo of the real table.


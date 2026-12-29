# How the arms learn from one build to the next

Before each build the program reads what earlier ones taught. After each it writes down what happened. Nobody has to do anything for that.

    python scripts/lego.py learned                        what earlier builds taught; moves nothing
    python scripts/lego.py note "what you saw"            keep it with the last build
    python scripts/lego.py note "I laid 26 flat" --touched   the same, and somebody helped by hand

## What is kept

`experience/builds.json`, one line for each build, in git: when, design, speed, how long, starts by hand, calls for help, and for each brick that gave
trouble what was wrong, what the arm did about it, and whether the brick was on after that. It is read from `logs/build.log`, which stays on this
computer. A start that goes on with the same model belongs to the same build.

## What it is used for

- **Speed.** Without `--speed`, a build takes the one at which whole builds took the least time (0.8 today). With no whole build on record it is 0.5.
- **Bricks to watch.** Those that gave trouble in more than one build are named before the start.
- **What works.** For each kind of trouble: how often each remedy ended with the brick on. "Worked" means the brick was on next, without another repair.
- **Proof.** See below.

It doesn't change by itself how an arm moves, or any limit. If the numbers say another remedy is better, a person or Claude changes the program,
practises it on the computer, and it has to be proven again.

## When something counts as verified

Two whole builds of the design, from an empty plate, with no restart by hand, no call for help and no hand on a brick, by the program as it is now.
One automatic second start is allowed: nobody helped. Any change to the program, to `arms.yaml` or to the design starts the count again; comments don't.
The program can't see a hand that helped, so say it with `--touched`.

## Teaching the arms something new

1. **Try it by hand.** One small step at a time with a person at the e-stop. Look after each one. Write down what worked and under which conditions.
2. **Make it a program.** Each step measures where things are now, moves, checks the result, and says why if it failed. No fixed positions from one try.
3. **Practise on the computer,** once plainly and once for every fault seen in step 1.
4. **Prove it.** Two whole real runs without help, by the same program. Until then it is called not verified.

The idea of records with evidence, the rule of two unattended runs, and these steps come from
[RAX](https://github.com/robot-agent-exploration/rax) (Apache-2.0). The code here is our own.

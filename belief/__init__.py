"""Belief analyzer for riichi mahjong (Majsoul Throne human logs).

Analysis-first belief model: combinatorial capacity prior + learned behavioral
evidence -> a constrained 34x4 expected-allocation matrix over the *four*
hidden regions:

* the three opponents' concealed hands, and
* the hidden wall (live wall + dead wall + unrevealed dora/ura indicator
  slots treated as ONE region -- the log cannot distinguish tiles between
  them).

Red fives (aka) are in play: each five has 3 black copies + 1 red; the
representation folds reds into their 34 tile types but tracks red identity
separately for feasibility and features.
"""

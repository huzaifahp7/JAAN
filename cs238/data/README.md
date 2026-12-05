# Preference data

`preferences.json` contains the three team members' recorded device preferences
and interruption costs. Participant IDs replace names in the experiment data.
The file contains only inputs used by this study.

- **Preferences:** 3 users × 3 contexts × 4 devices = 36 binary labels.
- **Asking costs:** one cost per user and context, giving nine values.
- **Device weights:** each incorrect device costs one unit per decision interval.
- **Transitions:** context persists with probability 0.8 between sessions and
  moves to either other context with probability 0.1. These probabilities are
  simulation assumptions.

The contexts are ordinary work, intensive work, and leisure. Devices are the desk
lamp, ambient light, fan, and background audio. A value of 1 means the participant
prefers the device on. The default environment uses these labels directly.

Speaker, location, activity, and answer noise are simulated. Increasing the number
of episodes supplies additional experimental trials, not additional human labels.
The experiments do not use generated text or raw household recordings.

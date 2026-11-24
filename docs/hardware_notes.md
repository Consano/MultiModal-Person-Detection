# Hardware notes and known issues {#page_hardware_notes}

Findings from testing on the board, and the reasons behind settings that look arbitrary.

## Memory (SDRAM)

<!-- TODO: fill in with current findings. Known so far: -->

- With the audio classifier using SDRAM (`USE_SDRAM 1`), the board crashed (flashing red LED,
  serial dead) about a minute in.
- With audio off, or microphone capture only (`AUDIO_DEBUG_MODE 1`), it ran clean.
- With SDRAM off at 160x120, it ran about 17 minutes with no crash.

## Camera timing

<!-- TODO: sensor clock setting in use (CLKRC), resulting frame rate, and why. -->

## Audio model

<!-- TODO: notes on the Edge Impulse export settings (see the table on the main page). -->

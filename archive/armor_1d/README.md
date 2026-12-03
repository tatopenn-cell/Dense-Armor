# Armor 1D, archived

The earlier `Armor`: a cleaning of one 1D series with a level `livello_ia` (`analizza`, `deriva`,
`referto`, `referto_json`, the command `dense-armor`). It is no longer part of the library, which
now has `Armor().arm(...)` only.

- `armor_1d.py`: the code, as the class `Armor1D`.
- `test_armor_1d.py`, `test_armor_cli_1d.py`: its tests. Run them with `pytest archive`.
- `armor_orca_1d.py`: the measure of the earlier call against Orca on the returns of the S&P 500.

Measured when it was archived (60 gaussian series of 300 samples): it finds 240 of 240 spikes, and
marks 8.3 % of the points of a clean series. It also replaces 13 % of the samples of a level that
moves and stays, which is the case that Orca labels `regime`.

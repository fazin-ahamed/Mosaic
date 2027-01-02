# Separate runs

The combined process hit the memory stall limit during timing. Discard it, including all throughput from its diagnostic portion. After recovery, use separate processes with a 6 GiB maximum, an additional 2048 MiB host-cache ceiling and equal actual slot maps. This also exercises the transfer path under stable, free RAM. The first 4-request run tested only tight placement and is excluded from the speed result.

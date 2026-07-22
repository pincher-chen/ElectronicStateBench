# Model-specific golden examples

All model directories use the same 10 paper/frozen-test material IDs listed in
`scripts/snapshot/data/rhohd43k_golden10.txt`.

| Model/input | Stored example | Files | Bytes |
|---|---|---:|---:|
| Charge3Net-HCD | restart-derived cube | 10 | 318,556,701 |
| ElectraFI-restart | restart-derived `CHGCAR.lz4` | 10 | 229,478,924 |
| Charge3Net-DCD | physical DCD pickle copy | 10 | 55,013,711 |
| EdenGNN-DCD | physical DCD pickle copy | 10 | 55,013,711 |
| HamGNN-H-fixed | fixed H graph `.pt` | 10 | 1,280,528,396 |
| HamGNN-DM-fixed | fixed DM graph `.pt` | 10 | 1,280,528,396 |
| HamGNN-DM-delta | D1 sidecar `.pt` | 10 | 255,633,756 |
| NextHAM-H-delta | sidecar + prepared cache | 20 | 831,920,433 |
| DeepH-E3-H-fixed | physical fixed H matrix tree | 110 | 302,003,827 |
| Common fixed DM matrix tree | matrix/DM reconstruction reference | 130 | 500,968,055 |

DCD and DeepH inputs are stored directly in their model directories. Charge3Net
and EdenGNN intentionally each retain a physical copy of the common DCD golden
set. `examples/common/` retains only the physical fixed-DM matrix reference.
There are no symbolic links in the package.

The examples are reference artifacts, not an alternate test set and not inputs
for reported aggregate metrics.

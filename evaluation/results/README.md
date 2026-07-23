# Released closed-loop results

These files were regenerated from the completed ABACUS benchmark on
2026-07-22 and extended with the completed DeepH-E3 run on 2026-07-23 using
`evaluation/scripts/analyze_scf_table4.py`.

- Core analysis job: `6132826`, `debug`, completed `0:0` in `00:16:36`.
- DeepH-E3 analysis job: `6142743`, `debug`.
- Attempted structures: 1,999 per initializer.
- Rows in `table4_details.csv`: 23,988 plus header (12 initializers).
- `table4_summary.csv` and `.json`: aggregate statistics used by the paper.
- `SHA256SUMS`: hashes of the public, path-free release files.

The private raw details CSV had SHA-256
`cd76686448021bd6ba238341f55b869b4077b37f159b9981a9d28f3a227adc9d`.
The path-bearing DeepH-E3 details CSV had SHA-256
`ac503acf4cd5cff7a7ec87b49b0fe9974fcf982cc00aa7cf487e5f91555959fb`.
The public details file removes only the two absolute log-path columns;
material IDs, convergence flags, iteration counts, and parsed SCF-loop times
are unchanged. The public analyzer can therefore reproduce the summary
without access to the cluster logs; see `../README.md`.

Internal case labels map as follows:

| Case | Paper label |
|---|---|
| `charge3net_tcd` | Charge3Net-E3-rho |
| `charge3net_dcd` | Charge3Net-E3-delta-rho |
| `edengnn_dcd` | EdenGNN-delta-rho |
| `electrafi_rho_direct` | ELECTRAFI-rho |
| `hamgnn_dm_direct` | HamGNN-Matrix-D |
| `hamgnn_dm_delta_updated` | HamGNN-Matrix-delta-D |
| `hamgnn_h_direct` | HamGNN-Matrix-H |
| `deephe3_h_direct` | DeepH-E3-H |
| `nextham_h_delta` | NextHAM-delta-H |

The three `oracle_*` rows re-inject the converged target through the same
interface and quantify headroom; they are not deployable initializers.

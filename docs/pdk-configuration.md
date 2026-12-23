# Process-specific placement inputs

Use explicit configuration for `buffering_fixed_buffer_master`,
`buffering_candidate_drive_strength_table`, and `openroad_vt_suffixes`.
For ICS55 v2, ECC supplies the 9T masters and VT suffixes. The drive table carries
its library identity and ordered `{drive_type_id, master_name, drive_strength}`
rows; ECC writes it from the frozen PDK profile. Masters must exist in the legal
buffer library, with finite positive strengths. Typed candidate buffering
accepts two or more rows and sizes its state tensors from the table.

The legacy option spelling `four_strength_table` is retained for configuration
compatibility; its row count is no longer fixed at four. The two-row regression
exercises candidate-state construction and selection of the configured master.

The OpenROAD bridge uses explicitly configured suffixes only; unmatched cells
remain separate families. The native classifier has a standalone compiled test.
The optional full OpenROAD bridge and CUDA paths still require builds/tests on
machines with those backends enabled. ECC-backend ICS55 v2 is the real-process
integration qualification for this change; arbitrary foundry qualification is
not implied.

For the manual CX55 OpenROAD matrix and margin search, set
`ECC_ICS55_BASELINE_ROOT` to the directory containing the v2
`<design>/workspace/config` trees. Both scripts read
`prtech/techLEF/N551P6M_ecos.lef` from `ECC_PDK_ROOT` or the Studio checkout's
`pdk/icsprout55-pdk`. This LEF already includes wire capacitances.

# Public PDB sequence example

## 1MEL: camel single-domain VH antibody and lysozyme

- RCSB entry: https://www.rcsb.org/structure/1MEL
- PDB DOI: https://doi.org/10.2210/pdb1mel/pdb
- Primary publication: Desmyter et al., *Crystal structure of a camel
  single-domain VH antibody fragment in complex with lysozyme* (1996),
  https://doi.org/10.1038/nsb0996-803
- FASTA source: https://www.rcsb.org/fasta/entry/1MEL/display
- RCSB data policy: https://www.rcsb.org/pages/usage-policy
- The PDB archive data are available under CC0 1.0; attribution is provided
  above. This does not change the project code's Apache-2.0 license.

The combined FASTA contains two distinct polymer entities from the entry:
the camel VHH (`A`, `B`; 148 deposited residues) and chicken lysozyme
(`C`/auth `L`, `D`/auth `M`; 129 deposited residues). The two single-record
FASTA files are identical to the corresponding combined records and can
be passed separately to the simulation CLI. The original FASTA order is
retained in the combined file (VHH first, lysozyme second). These are
deposited sequences, not necessarily all residues observed in coordinates;
the VHH FASTA includes a C-terminal tail and should not be assumed to be
only the natural antibody domain.

This is a real structural complex, not an affinity dataset. No `K_d`,
`K_a`, binding rate, or measured sequence-to-affinity mapping is included
or inferred here. The simulation's pH-dependent net charge is a coarse
estimate and does not identify the interface.

Source data for Cavity Protection of Valley Polaritons from Exchange and Phonon Scattering

Each .dat is UTF-8, tab-delimited, and has a column header.
Figure 1 and Figure S2 are schematics and are not included.
Figures 2/S3: (a) projected transition dipole strength in D^2; (b) exact Origin
line segment endpoints and energy values. Missing values are empty fields.
Two consecutive endpoints identify each level within a temperature/mode.
Excitonic and photonic contributions are encoded by horizontal segment lengths
in the Origin source, on a total span of two plotting x units per state.
Figures 3/S4: eight active-state exciton populations. The filenames indicate LRExc status.
The eight population columns follow the same physical labels for all cases.
Their prepared-state identifiers are SE5, SE8, SE1, SE4, SE6, SE2, SE7, SE3.
Match these identifiers to the labels array before selecting state indices.
Figures 4/S5/S8/S9: time in ps, with LP, individual intermediate states, UP,
and LP+N (sum of the seven intermediate states plotted as a single curve).
Figure 5: unrounded absolute valley polarization at 4 ps (active-state output).
Figure S1: bands 21-34, BSE marker and envelope weights, and raw mesh marginals.
Figures S6/S7: mean NAC magnitudes in meV, with rows and columns in
ascending energy order. The plot places Pol-LP at the bottom of the y axis.
MANIFEST.tsv identifies the local project-relative source for each file.

Scope of the archive
The full simulation inputs and outputs together amount to terabytes
(TB). Uploading the complete collection is impractical. This archive includes
the numerical data underlying the quantitative figures, the simulation code,
and one representative prepared input file. Requests for specific additional
inputs or outputs may be directed to the corresponding author.

Simulation example: MoSe2, 100 K, LCP, LRExc enabled by default.
The annotated Python driver uses NumPy, and the single NPZ input includes
the nuclear frames and production settings. The following example runs one
initial structure with 400 stochastic trajectories for 4 ps:

  python run_fssh.py MoSe2_100K_LCP.npz --ic 0 --out example_output

For a short installation check, append --time-fs 2. For the matched control,
append --disable-lrexc. The published averages use all 200 initial structures.

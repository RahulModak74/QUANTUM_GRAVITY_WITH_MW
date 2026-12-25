COMSOL & Ansys vs MW*: search instead of solve — a battery example

Ask COMSOL or Ansys how a battery pack will age and they answer the only way they can: solve the equations again. One licensed run for one pack, one duty cycle, one set of assumptions. Change the temperature, the charging habit or the pack size, and you solve again. The answer is a single number with no sense of how sure it is. And the pack it describes is a simulated one, not the one sitting in your vehicle.

MW* answers by searching instead.

Step 1 — Training data from an open-source solver. We use PyBaMM, the open-source battery simulator, to create the training data: thousands of simulated packs across chemistries, temperatures, duty cycles and ageing paths.

Step 2 — One manifold. MW* learns the laws of battery ageing from that data as Bayesian priors, and builds one manifold that holds every healthy and ageing state those laws allow.

Step 3 — Known-truth gates. Before it is trusted, the manifold must pass checks against packs whose true answers are already known.

Step 4 — Search, not solve. Now a real pack's BMS log, the export every vendor and telematics system already produces, is simply placed on the manifold. Its position gives the answer: real health, the weakest cell, remaining life under your duty cycle, and a P10/P50/P90 range around every number. No re-solving, no licence, a laptop CPU is enough.

Why it matters: the pack on paper is not the pack in the field. A used EV priced at 73% battery value can be holding far less real health. That gap lands on lenders, fleet operators and buyers. A solver can't see it, because it only knows the pack you describe to it. MW* reads the pack you actually have.

It also chooses the right test. In a blind trial, MW* picked the single most informative experiment, then put the hidden lithium-plating share at 48–59%. The sealed answer, opened afterwards, was 56%.

The trade-off: COMSOL and Ansys trade money for solving. MW* trades Bayesian statistics and geometry for licences and clusters. Mathematics replaces capital expenditure, and any engineer, dealer or fleet operator with a laptop is in play.

Try it on your own pack's BMS log: https://batteryanalytics.bayesiancybersecurity.com

The mathematics behind MW*, open source: https://github.com/RahulModak74/MW_Geometric_Intelligence

*MW = Modak–Walawalkar

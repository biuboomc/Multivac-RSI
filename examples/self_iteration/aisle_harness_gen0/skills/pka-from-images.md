---
name: pka-from-images
description: Estimate an indicator's pKa values from absorbance spectra plotted at several known pH values.
---
1. Open every spectrum image. For each pH, note the wavelength of each peak and which peak dominates.
2. Axes are scaled per image, so compare shapes and peak positions, not absolute heights.
3. Order the buffers by pH. A pKa lies where the dominant form changes: between the last pH that looks like one form and the first that looks like the other.
4. A spectrum that shows both peaks about equally sits near a pKa; place the estimate at that pH.
5. Count the transitions; give one pKa per transition, each inside the stated range.

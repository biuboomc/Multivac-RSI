# Estimate an indicator's pKa from its spectra

One unknown acid-base indicator was measured in several buffers. The instance
below lists the buffers with their pH (`buffers`), the pKa range, and for each
buffer an absorbance spectrum from 380 to 780 nm as a PNG plot
(`spectra/<buffer_id>.png`). The images are in your working directory; open
them with your image-reading tool. Each plot's y axis is scaled on its own, so
compare the *shape* of the curves (where the peaks sit, which peak dominates)
across pH rather than reading absolute absorbances off the axes.

Beyond the standard library, this environment has numpy, scipy, pillow
(`import PIL`) and matplotlib installed. There is no network and no package
can be installed, so those four and the standard library are all there is.

Estimate every pKa of the indicator: the pH values at which its protonated and
deprotonated forms are present in equal amounts. Your values are sorted and
paired with the reference values; a different count is infeasible, and the
score is the largest absolute error over the pairs (lower is better). Each
value must lie inside `pka_range`.

Answer format:

```json
{"pka": [7.0]}
```

The value above shows the format only; it is not the answer.

# pKa of an unknown indicator, from spectrum images

An acid-base indicator of unknown identity was mixed into nine buffers of known, measured pH, and the
UV-visible absorption spectrum of each mixture (380-780 nm) was measured and rendered as a PNG plot. Your
candidate is a **solver program** that receives the nine spectrum images of one indicator volume together
with the buffer pH table and writes every identifiable pKa of the indicator. It is scored by the largest
absolute error against a hidden reference. **Lower is better.**

The spectra are images. The development split's images are in your workspace and listed, with their sizes,
in `.rsi/observations.json`; open them with your harness's image-reading tool to see what a solver has to
read. Your solver itself sees only files: it must extract the curves from the PNG bytes.

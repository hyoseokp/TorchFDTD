# TorchFDTD film: an inverse-designed splitter and a metalens in 3D

[![A silicon wavelength splitter takes shape during inverse design, routes two pulses, and a metalens focuses a third](torchfdtd-film.webp)](torchfdtd-film.mp4)

32 seconds, 1920 × 1080, 24 frames/s, no audio. [MP4](torchfdtd-film.mp4) · [Scripts](../../examples/visualization/film)

Every light field in the film is a recorded full 3D TorchFDTD solution. The scenes are
rendered with three.js. All runs used the PyTorch kernels on a four-core CPU in FP32.

## Scenes

1. **Inverse design.** A 3 × 3 µm region of a 200 nm silicon film on oxide becomes a wavelength
   splitter in 47 updates. The gradient comes from the discrete adjoint of the 3D run. The grid is
   104 × 80 × 28 cells of 50 nm with 1,050 steps. The height of the surface shows the projected density of
   each iterate, and the glow shows |E|² at 1.31 µm (blue) and 1.55 µm (amber), recorded for each iterate.
   The two percentages are the flux in the intended output guide divided by that of a straight guide.
   They fall for a few updates each time the projection is made steeper.
2. **Pulses.** One pulse at each wavelength runs through the last iterate, on a longer domain.
   The film shows |E|² averaged over about an optical cycle. The two pulses are separate runs drawn together.
3. **Metalens.** A 1.55 µm pulse crosses 448 silicon pillars, 1 µm tall on a 0.5 µm pitch on oxide,
   designed for a focal length of 6 µm. The grid is 272 × 272 × 212 cells (15.7 million) of 50 nm. The glow
   shows the instantaneous |Ex|, so each bright shell is half a wavelength from the next.

## What is computed and what is drawn

- The final iterate sends 72% of 1.31 µm into the upper guide and 87% of 1.55 µm into the lower one, with
  less than 1% in the wrong guide. These numbers belong to the projected density, whose edge cells
  have intermediate permittivity. Thresholding it to hard 50 nm pixels, without further optimization, gives 37% and 58%.
  The film is a demonstration, not a fabrication-ready design.
- Infrared light has no visible color. Blue, amber and the red-to-gold ramp of the metalens are chosen for display.
- Brightness follows a power of the field with one fixed scale per scene. It is not normalized frame by frame.
- Surfaces near the light are tinted by a blurred copy of the same field. Studio lights, depth of field, bloom,
  the floor beyond the domain and the waveguides beyond the domain are part of the rendering, not of the calculation.
- The field boxes fade out at their edges. The light continues beyond them.

## Reproduce

From a source checkout with TorchFDTD installed. The calculations take about two hours on four CPU cores, and
rendering without a GPU takes about another hour.

```sh
pip install contourpy scikit-image
npm install && npm install --no-save @fontsource/inter && npx playwright install chromium
cd examples/visualization/film
python splitter_design.py
python splitter_fields.py cw 4 0 48
python splitter_fields.py pulse 4 1.31 1.55
python metalens_field.py lib
python metalens_field.py run
python prepare.py design cw pulse lens
node render.cjs chip,lens 1920 1080 10 .95 ../../../results/film/frames design:0-228/1 pulse:0-228/1 lens:0-228/1 end:0-84/1
```

`render.cjs` writes one JPEG per frame, which FFmpeg joins in the order design, pulse, lens, end.

# TalbotScatter

TalbotScatter reads phase-stepped grating images of sheet specimens. It uses independently masked 16-bit detector frames from the specimen and the empty channel to map transmission, signed differential phase and attenuation of fringe visibility. It also compares measured grating directions and independently repeated acquisitions.

## Start

Run **./start.sh** from this directory and open [the local workbench](http://127.0.0.1:20650). Docker Compose builds the Python 3.11 image, binds only to loopback and stores the library in the **talbotscatter-250-data** Docker volume. Override the host port with **TALBOTSCATTER_HOST_PORT** and the volume name with **TALBOTSCATTER_VOLUME**. Run **./start.sh stop** to stop the service. The Docker build installs the pinned dependencies in requirements.lock, using .wheelhouse if supplied.

## Open and measure

Select **Open teaching study** to load primary and independent return acquisitions of the same synthetic woven laminate. Each acquisition has its own detector images, masks, covered references and recorded phase positions. A separate synthetic edge target is available in **Reference geometry**. The synthetic label remains attached to the source and results.

| Workbench entry | Input and result |
| --- | --- |
| Original frame | Native 16-bit frame, independent support raster, detector clipping, and coordinate and count of a selected pixel. |
| Detector reference | Illuminated frame with neighboring covered originals. The result reports corrected counts, actual clock brackets, and covered drift. |
| Fringe trace | One recorded turn and detector coordinate. Plot valid phase positions, fitted counts and residuals for specimen and empty channel. |
| Transmission | Divide the fitted specimen mean by the empty-channel mean. Show retained support, uncertainty estimate and optional line profile. |
| Differential phase | Read signed principal-branch phase of the normalized complex first-harmonic ratio. Summaries use circular quantities. |
| Dark-field attenuation | Map −ln(specimen visibility / empty visibility) where the ratio is resolved. View empty visibility separately. |
| Directional tensor | Fit in-plane attenuation from at least three independent grating directions at the same sensitivity. View coefficients, conditioning and retained directions. |
| Angular witness | Withhold one recorded direction from the tensor fit. Compare measured and predicted attenuation on common support. |
| Sensitivity change | Compare measured turns at the same direction with different sensitivities. Read finite change with the transmission check. |
| Independent return | Compare an independently recorded acquisition with matching specimen, datum and condition. Inspect transmission, phase, attenuation and common masks. |

Checks on the same source include phase-span coverage, harmonic residuals, interleaved held-frame predictions, principal orientation, local phase slopes, resolved carrier coherence, leave-one-direction-out influence and independent empty-beam drift. The **Region and fit settings** drawer accepts an exclusive rectangle in native coordinates. Click a measured image to see the stored coordinate, layer value or reason for missingness. The **Measurement receipt** shows selected originals and calibration readbacks.

## Import and preserve

A native ZIP contains **capture.json**, a 16-bit grayscale PNG in **frames/** per exposure, and a matching 8-bit grayscale 0/255 PNG in **masks/**. The manifest contains:

- Format talbotscatter-capture/1, title, specimen_id, revision, and kind (synthetic or observed).
- grid with width, height, pitch in mm, two-coordinate origin in mm, detector ID and datum ID.
- camera with floor and ceiling codes, calibrated linear interval, minimum empty mean signal and nominal covered noise in ADU.
- frames declaring name, optical role, recorded seconds, phase in radians for specimen or empty frames, and SHA-256 digests of both exact PNGs.
- dark listing chronological covered frames, optional diagnostics listing separate non-phase calibration frames, and turns listing specimen and empty phase series, physical grating angle, relative sensitivity and declared use (fit, witness or sensitivity).

The capture limit is 28 MiB zipped and 44 MiB expanded. A grid is at most 384 pixels on a side and 80,000 pixels total, with at most 128 original/mask pairs and 5–12 steps per optical series. The local library permits 90 acquisitions, 150 saved measurements and 760 MiB of data payloads.

Use **Separate originals ZIP** to take a prepared directory structure out of the workbench. Its setup.json records the physical declarations and accepts separately supplied original and support files. **Contact sheet** exports original thumbnails, per-original coverage and acquisition inventory. A zero detector count and an unavailable observation have separate meanings.

**Save** freezes the calculation and source hashes. From a saved result download original ZIPs, numerical rasters with flags, native-grid CSV, the report and an evidence ZIP. Evidence import verifies source bytes and reruns the stored operation before restoring. Both source-packet and evidence imports use the **Import study** dialog.

## Numerical scope

The principal reduction fits a+b cos(φ)+c sin(φ) using recorded and potentially nonuniform phase steps. Covered counts use native chronological bracketing. Local uncertainty propagates fitted residuals and nominal covered noise and omits shared systematic effects. Differential phase tracks the recorded origin and wraps to a principal branch. The tensor screens insufficient independent directions or strongly nonphysical eigenvalues. Sensitivity change is a finite comparison. The application only processes program-generated or supplied image data.

## Reproducibility

talbotscatter/operations.py binds each result to its source digests. Modules native, detector, fringe, channels, tensor and comparison trace the numerical path from original detector bytes to preserved rasters. Modules storage, reporting, intake and exchange provide evidence handling. static/ implements the browser controls.

    python3 scripts/count_backend.py --project-root . --source-root talbotscatter --output /tmp/talbotscatter-backend.json

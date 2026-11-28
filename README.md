# BeamBench

BeamBench is a local workbench for comparing focal spot captures from a microscope detector. It reads native bright regions, integrated linear luminance, dimensions and channel ceiling hits on the original image grid. A saved focal spot can be reopened on an aligned repeat to check its measured footprint, coverage and brightness. The other detector tools measure original row profiles, bright area, fixed cells, dark backgrounds, edge spill, saturated plateaus and isolated hot samples.

Run `docker compose up --build -d` from this directory and open `http://127.0.0.1:8217`. Choose **Open optical target BB-7** to load the synthetic exercise, then **Focal spot ledger**. Use **Save finding**, choose **BB-7 · Spot repeat**, and use the **Saved focal spot** menu in **Spot repeat check**. The original image and its independent coverage mask remain available in the workspace. Each capture can also be uploaded with its own scale, orientation and optional original coverage image.

Integrated light is the sum of linearized image samples, in image units. A clipped sample means that at least one channel reached its encoded limit. BB-7 is a generated optical inspection fixture. [MicroscopyU describes the relationship between digital camera samples and detector saturation.](https://www.microscopyu.com/digital-imaging/fundamentals-of-digital-imaging)

Stored findings support original-image download, tamper checks, report reproduction and a local exchange archive. The generic image import, crop-free sampling, comparison and archive tools are shared with LayerBench. The focal spot, detector and repeat tools and BB-7 workspace are native to BeamBench.

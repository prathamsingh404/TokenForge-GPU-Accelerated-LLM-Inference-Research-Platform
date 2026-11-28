# Inference workbench design audit

The original audit below describes the previous interface. The current dashboard uses the supplied Aura AI Automation 84 export, including its animated background, pipeline nodes, workflow cards, horizontal gallery, and responsive layouts. Its prompts and benchmark controls open the local workbench. The fonts, scene, textures, and styles ship with the application.

The dashboard serves engineers running local language models. Their first decision is which checkpoint to load. Their next question is whether a real generation produced the timing and memory values they see. The previous template hid experiment navigation on small screens, offered a mobile menu without a handler, displayed readiness before loading weights, and treated each measurement and control as a separate glass card. Inline particle animation and three external script dependencies competed with the work and made offline presentation fragile.

## Implemented interface

- **Navigation and layout.** Workbench and Experiments are always available. Desktop places model setup beside the generation console. On phones the same controls follow reading order. The expander for the experiment log uses a native disclosure control. Suites run inline with a stop button and explicit process completion status.
- **Visual direction.** Warm paper, charcoal-green readouts, condensed Barlow headings and a copper primary action identify a measurement instrument. Thin rules group related controls. The only graph displays the actual per-token stream. Its initial state contains an empty grid, and its text summary reports token count and peak throughput. Hardware occupancy has its own device-wide label.
- **Model and generation.** The checkpoint field accepts a Hub ID or a local path. Existing model choices remain available through suggestions. A successful load transfers emphasis to Generate text. The prompt stays in place after generation and past responses remain in session history. Precision, cache setting, and output budget are visible. An interruption retains partial output and communicates failure.
- **Evidence and feedback.** Server connection, checkpoint load, generate, capture, and suite execution have distinct status messages. The saved-run table reads SQLite through the comparison endpoint. Model timing, board-wide memory and profiler traces have explicit sources and units. Empty databases and unavailable hardware have textual states.
- **Delivery.** Local HTML, CSS, JavaScript and a bundled OFL font replace remote Tailwind, Chart.js, icon scripts, font requests and animated effects. FastAPI serves the assets, which are also included in the wheel. The changes are in `dashboard/templates/index.html`, `dashboard/static/` and `dashboard/app.py`.

## Verification

A Chromium browser loaded the running FastAPI application, selected a real checkpoint, sent a prompt, received four tokens, and read a positive server time to first token and generation rate. The test exercised experiment navigation, the log disclosure, the KV setting, and the generation output. A second browser check produced a CUDA profile and verified that an unavailable native compiler resulted in a failed suite and readable log. The numeric browser timings are functional evidence only.

| Check | Evidence |
|---|---|
| 320, 375, 390, 768, 1024, 1440 and 1920 CSS pixels | Document width matched viewport width at all seven sizes. All input, select and textarea controls had associated labels. No page JavaScript errors were observed. [Browser log](evidence/browser.json) |
| Full desktop and mobile layouts | Inspected the rendered screenshots, including empty telemetry, forms, experiments and saved-run table. [Desktop](evidence/dashboard-1440.png) · [Mobile](evidence/dashboard-390.png) · [Generated output](evidence/dashboard-generation.png) |
| Keyboard, reduced motion and accessibility | The skip link was reachable as the first Tab stop and activated via Enter. Chromium ran with reduced motion. axe-core 4.10.3 reported zero violations and one incomplete rule at each of 320 and 1440 pixels for the selected WCAG A/AA tags. [Checks](evidence/interface-checks.log) |
| Backend behavior | Tests compare the streamed token IDs with direct generation both with and without the KV cache, check invalid controls and token budgets, and exercise the no-model state. [Regression log](evidence/regression.log) |

The results cover the tested Windows browser. Screen-reader sessions, usability studies with independent participants, Safari/iOS and Firefox have not been performed. WCAG 2.2 AA is the target; the automated checks are partial. The profile page remains a generated technical report. Some benchmark suites require additional model downloads or a compiler.

To repeat the browser exercise, install Playwright in a verification environment, start the dashboard, set `TOKENFORGE_TEST_URL` to its local address, point `CHROMIUM_PATH` to Chromium if needed, and run `python reports/audit/browser_check.py`. The checkpoint used in the exercise must be available locally or downloadable. The script writes screenshots and prints a machine-readable result.

"""Opt-in real-browser tests of the qualitative site, not the physics engine."""

import importlib.util
import os
import threading
import unittest
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ENABLED = (
    os.environ.get("BHID_BROWSER_TESTS") == "1"
    and importlib.util.find_spec("playwright") is not None
)


@unittest.skipUnless(ENABLED, "Opt-in real browser verification: BHID_BROWSER_TESTS=1")
class SiteBrowserTests(unittest.TestCase):
    def setUp(self):
        from playwright.sync_api import sync_playwright

        class Handler(SimpleHTTPRequestHandler):
            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(ROOT)))
        self.addCleanup(self.server.server_close)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.playwright = sync_playwright().start()
        self.addCleanup(self.playwright.stop)
        executable = os.environ.get("LAB_CHROMIUM")
        channel = os.environ.get("BHID_TEST_BROWSER", "chromium")
        self.browser = self.playwright.chromium.launch(
            executable_path=executable,
            channel=channel if channel != "chromium" and not executable else None,
        )
        self.addCleanup(self.browser.close)
        self.context = self.browser.new_context(
            reduced_motion="reduce", viewport={"width": 1365, "height": 1000}
        )
        self.addCleanup(self.context.close)
        self.context.route(
            "**/*",
            lambda route: (
                route.continue_()
                if urlsplit(route.request.url).hostname == "127.0.0.1"
                else route.abort()
            ),
        )
        self.page = self.context.new_page()
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.goto(f"http://127.0.0.1:{self.server.server_port}/index.html")
        self.page.wait_for_function(
            "document.querySelector('#massBMetric').textContent === '4.0000'"
        )

    def change(self, element, value):
        self.page.locator(element).evaluate(
            "(node,value)=>{node.value=value;node.dispatchEvent(new Event('input',{bubbles:true}))}",
            str(value),
        )

    def test_browser_scores_are_illustrative_and_report_is_historical(self):
        self.change("#timeSlider", 900)
        self.assertIn(
            "Their sign supplies no evidence", self.page.locator("#findingText").inner_text()
        )
        self.assertIn(
            "not a measured information residual", self.page.locator(".info-caption").inner_text()
        )
        self.assertIn(
            "version 0.2.0 numerical audit", self.page.locator(".report-card").inner_text()
        )
        self.assertEqual(self.errors, [])
        if os.environ.get("BHID_SCREENSHOT"):
            path = Path(os.environ["BHID_SCREENSHOT"])
            path.parent.mkdir(parents=True, exist_ok=True)
            self.page.screenshot(path=str(path), full_page=True)

    def test_diffusion_cannot_restart_after_the_illustration_hits_the_cutoff(self):
        for element, value in (
            ("#m0Control", 2),
            ("#alphaControl", 0.8),
            ("#sigmaControl", 0.15),
            ("#floorControl", 100),
        ):
            self.change(element, value)
        for time in (600, 700, 800, 900, 1000):
            self.change("#timeSlider", time)
            self.assertEqual(self.page.locator("#massBMetric").inner_text(), "1.0000")
        self.assertEqual(self.errors, [])

    def test_controller(self):
        page = self.page
        loc = page.locator

        def sample(command=""):
            page.evaluate(
                "()=>{" + command + ";return new Promise(resolve=>"
                "requestAnimationFrame(()=>requestAnimationFrame(()=>resolve(true))))}"
            )

        def tap(index):
            sample(f"pro.buttons[{index}].pressed=true")
            sample(f"pro.buttons[{index}].pressed=false")

        page.add_init_script("""
// Sparse slots, with the wake button already held.
window.pro={index:2,id:"Nintendo Switch Pro Controller (057e)", connected:true,
    mapping:"standard",axes:[0,0,0,0],
    buttons:Array.from({length:18},()=>({pressed:false,value:0}))};
pro.buttons[1].pressed=true;
Object.defineProperty(navigator,"getGamepads",{value:()=>[null,null,pro]});
// Observe the rendered position without exposing or mutating the model.
const proto=CanvasRenderingContext2D.prototype, original=proto.translate;
proto.translate=function(x,y,...args){
    if(this.canvas.id==="spaceCanvas")window.positionX=x;
    return original.call(this,x,y,...args);
};
""")
        page.reload()
        sample()
        self.assertEqual(loc("#padName").text_content(), "Switch Pro connected")
        self.assertFalse(loc("#padPanel").is_visible())
        sample("pro.buttons[1].pressed=false")
        tap(9)
        sample()
        origin = page.evaluate("positionX")
        sample("pro.axes[0]=0.1")
        sample("pro.axes[0]=0")
        self.assertAlmostEqual(page.evaluate("positionX"), origin)
        sample("pro.axes[0]=0.93")
        sample("pro.axes[0]=0")
        self.assertGreater(page.evaluate("positionX"), origin)
        tap(0)
        self.assertAlmostEqual(page.evaluate("positionX"), origin, delta=0.5)

        self.assertEqual(loc("#timeSlider").input_value(), "0")
        tap(5)
        self.assertEqual(loc("#timeSlider").input_value(), "200")
        tap(7)
        self.assertEqual(loc("#timeSlider").input_value(), "210")
        tap(3)
        self.assertEqual(loc(".mode-btn.active").get_attribute("data-mode"), "a")
        tap(15)
        self.assertEqual(loc("#m0Control").input_value(), "4.1")
        self.assertEqual(loc("#padValue").text_content(), "4.10")
        tap(13)
        tap(14)
        self.assertEqual(loc("#gammaControl").input_value(), "1.9")
        tap(2)
        self.assertIn("packet injected", loc("#toast").text_content())
        tap(1)
        self.assertEqual(loc("#runState").text_content(), "Simulation running")

        # A held control must advance again after the initial step.
        sample("pro.buttons[7].pressed=true")
        first_step = float(loc("#timeSlider").input_value())
        page.wait_for_function(
            "value => Number(document.querySelector('#timeSlider').value) > value",
            arg=first_step,
            timeout=3500,
        )
        sample("pro.buttons[7].pressed=false")
        self.assertGreater(float(loc("#timeSlider").input_value()), first_step)
        tap(1)
        tap(8)
        self.assertTrue(loc("#padPanel").is_visible())
        self.assertEqual(loc("#playButton").get_attribute("aria-label"), "Play evaporation")
        tap(7)
        self.assertTrue(loc("#padLayout:focus").count())
        loc("#padDead").fill("24")
        loc("[data-bind=top]").click()
        tap(2)
        self.assertEqual(loc("[data-bind=top] small").text_content(), "#2")
        self.assertEqual(loc("[data-bind=left] small").text_content(), "#3")
        page.reload()
        sample("pro.buttons[1].pressed=false")
        tap(8)
        self.assertEqual(loc("#padDead").input_value(), "24")
        self.assertEqual(loc("[data-bind=top] small").text_content(), "#2")
        loc("#padReset").click()
        loc("[data-bind=back]").click()
        sample("pro.connected=false")
        self.assertFalse(loc("#padCapture").is_visible())
        sample("pro.mapping='';pro.connected=true;pro.buttons[1].pressed=true")
        self.assertTrue(loc("#padPanel").is_visible())
        self.assertIn("Raw input", loc("#padTip").text_content())
        sample("pro.buttons[1].pressed=false")
        tap(0)
        self.assertFalse(loc("#padPanel").is_visible())
        tap(9)
        tap(1)
        sample("pro.connected=false")
        self.assertEqual(loc("#playButton").get_attribute("aria-label"), "Play evaporation")
        self.assertFalse(loc("#padKeys").is_visible())
        self.assertEqual(self.errors, [])


if __name__ == "__main__":
    unittest.main()

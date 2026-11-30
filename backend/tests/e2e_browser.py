"""Drives the real UI in headless Chromium. Start the API first (fresh database), then: BASE=http://localhost:8000 python tests/e2e_browser.py
If your server logs to a file, set SERVER_LOG so the reset-password link can be read from it."""
import re, time, os, tempfile
import numpy as np
from PIL import Image, ImageDraw

# synthetic lesion photo used for the upload
_a=np.full((700,900,3),(205,160,140),np.uint8)
_im=Image.fromarray(np.clip(_a+np.random.default_rng(5).normal(0,6,_a.shape),0,255).astype('uint8'));ImageDraw.Draw(_im).ellipse((330,230,570,470),fill=(150,50,50))
LESION=os.path.join(tempfile.mkdtemp(),'lesion.png');_im.save(LESION)
from playwright.sync_api import sync_playwright
import os
B=os.environ.get("BASE","http://localhost:8000"); errs=[]; ok=lambda n,c: print(("PASS " if c else "FAIL ")+n) or (c or errs.append(n))
with sync_playwright() as p:
    br=p.chromium.launch(); pg=br.new_page(viewport={"width":1200,"height":900}); logs=[]
    pg.on("console",lambda m: logs.append(m.text) if m.type=="error" else None); pg.on("pageerror",lambda e: logs.append("PAGEERROR "+str(e)))
    def register(email,role="patient",name="Tester"):
        pg.click("#sw"); pg.fill("#n",name); pg.fill("#e",email); pg.fill("#p","password123"); pg.click("form button")
    pg.goto(B); pg.wait_for_selector("#sw")
    register("pat@x.com"); pg.wait_for_selector("text=Hello, Tester"); ok("patient lands on patient dashboard after signup", pg.locator("h2",has_text="Hello, Tester").count()==1)
    # cases: create a case with allergies, then new scan on it
    pg.click("nav >> text=Cases"); pg.wait_for_selector("#n_age"); pg.fill("#n_age","41"); pg.select_option("#n_loc","Arm / hand"); pg.fill("#n_all","penicillin"); pg.fill("#n_hist","eczema")
    pg.click("button:has-text('Create case')"); pg.wait_for_selector("#cs"); ok("create-case form -> analyze with that case preselected", pg.locator("#cs").input_value()=="1")
    # photo editor: rotate, crop, quality check, confirm
    pg.set_input_files("#fi",LESION); pg.wait_for_selector("#ed",state="visible"); w0=pg.evaluate("document.querySelector('#cv').width")
    pg.click("button:has-text('Rotate right')"); w1=pg.evaluate("document.querySelector('#cv').width"); ok(f"rotate swaps canvas dimensions ({w0}->{w1})", w1!=w0)
    bb=pg.locator("#cv").bounding_box(); pg.mouse.move(bb["x"]+bb["width"]*.15,bb["y"]+bb["height"]*.15); pg.mouse.down(); pg.mouse.move(bb["x"]+bb["width"]*.85,bb["y"]+bb["height"]*.85,steps=5); pg.mouse.up()
    pg.click("button:has-text('Apply crop')"); w2=pg.evaluate("document.querySelector('#cv').width"); ok(f"crop shrinks canvas ({w1}->{w2})", w2<w1)
    pg.screenshot(path="/tmp/shot_editor.png")
    pg.click("#chk"); pg.wait_for_selector("text=Quality:"); q=pg.locator("#qr").inner_text(); print("   quality panel:", q.replace("\n"," | ")[:160])
    btn="text=Confirm and analyze" if pg.locator("text=Confirm and analyze").count() else "text=Analyze anyway"; pg.click(btn)
    pg.wait_for_selector("h2:has-text('Analysis #1')",timeout=20000); pg.wait_for_function("[...document.querySelectorAll('img[data-a]')].every(i=>i.naturalWidth>0)",timeout=10000)
    txt=pg.inner_text("#app"); ok("result shows 3 hydrated images", pg.locator("img[data-a]").count()==3)
    ok("result shows image id, status completed, taken date", "status completed" in txt and "taken " in txt and "Image " in txt); ok("simulated banner shown", "Simulated result" in txt); ok("quality labels are readable (no raw keys)", "lesion_complete" not in txt and "Lesion not cut off" in txt)
    pg.screenshot(path="/tmp/shot_result.png",full_page=True)
    # second scan appended to the same case from Cases page
    pg.click("nav >> text=Cases"); pg.wait_for_selector("button:has-text('New scan')"); pg.click("button:has-text('New scan')"); pg.wait_for_selector("#cs"); ok("'New scan' on a case preselects it and hides the case form", pg.locator("#cs").input_value()=="1" and not pg.locator("#cf").is_visible())
    # history shows the scan, then logout revokes server-side
    pg.click("nav >> text=History"); pg.wait_for_selector("table"); ok("history lists the scan", "#" in pg.inner_text("table"))
    tok=pg.evaluate("sessionStorage.getItem('t')"); pg.click("text=Log out"); pg.wait_for_selector("#sw"); time.sleep(.5)
    ok("old token rejected after logout (server-side revoke)", pg.evaluate("t=>fetch('/api/auth/me',{headers:{Authorization:'Bearer '+t}}).then(r=>r.status)",tok)==401)
    # forgot / reset password via UI
    pg.click("#fg"); pg.fill("#e","pat@x.com"); pg.click("form button"); pg.wait_for_selector("text=reset link has been sent"); time.sleep(.5)
    link=re.findall(r"#reset=([\w\-\.]+)",open(os.environ.get("SERVER_LOG","/tmp/srv.log")).read())[-1]
    pg.goto("about:blank"); pg.goto(f"{B}/#reset={link}"); pg.wait_for_selector("text=Choose a new password"); pg.fill("#p","brandnewpass1"); pg.click("form button"); pg.wait_for_selector("text=Password updated")
    pg.fill("#e","pat@x.com"); pg.fill("#p","brandnewpass1"); pg.click("form button"); pg.wait_for_selector("text=Hello, Tester"); ok("reset-password link works and new password signs in", True)
    # Sign-up can request elevated roles but never grants them directly.
    for role in ("clinician", "researcher", "admin", "ml_engineer"):
        result=pg.evaluate("role=>fetch('/api/auth/register',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:'self-'+role+'@example.com',password:'password123',role})}).then(async r=>({status:r.status,body:await r.json()}))",role)
        ok(f"self-registration request for {role} stays patient until admin approval", result["status"]==200 and result["body"]["user"]["role"]=="patient" and result["body"]["user"]["requested_role"]==role)
    print("\nconsole/page errors:", logs or "none"); br.close()
print("\nFAILED:", errs or "none")

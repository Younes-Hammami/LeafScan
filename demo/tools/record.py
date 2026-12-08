# Pilote la vraie appli LeafScan dans un "téléphone" et enregistre la démo (images CDP haute qualité).
#   vidvenv\Scripts\python record.py <dossier frames> <photo olive malade> <photo pomme> <photo olive saine>
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

FRAMES = Path(sys.argv[1])
OLIVE_SICK, APPLE, OLIVE_OK = sys.argv[2:5]
URL = "http://127.0.0.1:5098/stage"


async def main():
    FRAMES.mkdir(parents=True, exist_ok=True)
    log = []
    arrival = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=True)
        page = await browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        await page.goto(URL)
        await page.wait_for_load_state("networkidle")
        app = page.frame_locator("#phone")
        frame = next(f for f in page.frames if f != page.main_frame)
        await app.locator(".crop").first.wait_for()

        cdp = await page.context.new_cdp_session(page)

        def on_frame(ev):
            i = len(log)
            (FRAMES / f"{i:05d}.jpg").write_bytes(base64.b64decode(ev["data"]))
            log.append(ev["metadata"]["timestamp"])
            arrival.append(time.monotonic())
            asyncio.ensure_future(cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]}))

        cdp.on("Page.screencastFrame", on_frame)
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": 1920, "maxHeight": 1080})

        async def wait(s):
            await page.wait_for_timeout(int(s * 1000))

        async def caption(step, title, text):
            await page.evaluate("([a,b,c]) => caption(a,b,c)", [step, title, text])

        async def tap(locator):
            box = await locator.bounding_box()
            await page.evaluate("([x,y]) => tap(x,y)", [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2])
            await wait(0.35)

        async def scroll_to(sel, offset=12):
            await frame.evaluate("([s,o]) => { const e=document.querySelector(s);"
                                 " window.scrollTo({top: e.getBoundingClientRect().top + scrollY - o, behavior:'smooth'}); }",
                                 [sel, offset])

        async def scroll_top():
            await frame.evaluate("() => window.scrollTo({top:0, behavior:'smooth'})")

        async def diagnose(crop_label, photo):
            await tap(app.locator(".crop", has_text=crop_label))
            await app.locator(".crop", has_text=crop_label).click()
            await wait(1.4)
            await tap(app.locator("label[for=file-camera]"))
            await app.locator("#file-gallery").set_input_files(photo)
            await wait(0.6)
            await scroll_to("#analyze", 520)

        # 0:00 — titre
        await page.evaluate("show('card-title')")
        await wait(7.5)
        # 0:06 — comment ça marche
        await page.evaluate("show('card-how')")
        await wait(10)

        # 0:16 — démo 1 : olivier malade
        await caption("Démonstration", "LeafScan sur le téléphone",
                      "Une application web en français, pensée pour l'agriculteur : <b>5 cultures</b> dans un seul modèle.")
        await page.evaluate("hideCards()")
        await wait(4.5)
        await caption("Étape 1", "Choisir la culture", "L'agriculteur indique ce qu'il cultive : ici, l'<b>olivier</b>.")
        await wait(1.8)
        await caption("Étape 2", "Photographier une feuille",
                      "Le bouton ouvre l'appareil photo du téléphone. Une feuille, sur un fond uni, à la lumière du jour.")
        await diagnose("Olivier", OLIVE_SICK)
        await wait(3.2)
        await caption("Étape 3", "Analyser", "La photo est envoyée au modèle : réponse en moins d'une seconde.")
        await wait(1.6)
        await tap(app.locator("#analyze"))
        await app.locator("#analyze").click()
        await app.locator("#result").wait_for(state="visible")
        await wait(1.2)
        await caption("Résultat", "Œil de paon détecté",
                      "Maladie fongique de l'olivier, reconnue avec <b>100 %</b> de confiance.")
        await wait(4.5)
        await scroll_to("#r-advice", 90)
        await caption("Conseils", "Que faire, concrètement",
                      "Traitement, action immédiate et prévention, en français.<br><b>Conseils indicatifs, à valider par un agronome.</b>")
        await wait(6.5)
        await scroll_to(".images", 120)
        await caption("Explicabilité", "Où le modèle a regardé",
                      "La carte <b>Grad-CAM</b> montre les zones décisives : le modèle s'appuie bien sur les <b>taches de la feuille</b>, pas sur le fond.")
        await wait(6.5)
        await scroll_to("#r-probs", 140)
        await caption("Transparence", "Toutes les possibilités",
                      "La probabilité de chaque maladie est affichée. En dessous de 60 % de confiance, l'appli conseille de reprendre la photo.")
        await wait(5)

        # 1:00 — démo 2 : pommier
        await tap(app.locator("#again"))
        await app.locator("#again").click()
        await wait(0.6)
        await scroll_top()
        await caption("Même modèle, autre culture", "Le pommier",
                      "Une photo prise au verger : on choisit simplement <b>Pommier</b>, le modèle change de tête de classification.")
        await wait(2.2)
        await diagnose("Pommier", APPLE)
        await wait(2.2)
        await tap(app.locator("#analyze"))
        await app.locator("#analyze").click()
        await app.locator("#result").wait_for(state="visible")
        await wait(1.2)
        await caption("Résultat", "Rouille du pommier",
                      "Diagnostic correct, avec les conseils adaptés au pommier.")
        await wait(4)
        await scroll_to(".images", 120)
        await caption("Explicabilité", "Les taches orangées",
                      "Le Grad-CAM se concentre sur les <b>pustules de rouille</b>.")
        await wait(5)

        # 1:22 — démo 3 : feuille saine
        await tap(app.locator("#again"))
        await app.locator("#again").click()
        await wait(0.6)
        await scroll_top()
        await caption("Et une feuille saine ?", "Pas de fausse alerte",
                      "Retour à l'olivier, avec une feuille en bonne santé.")
        await wait(2)
        await diagnose("Olivier", OLIVE_OK)
        await wait(1.5)
        await tap(app.locator("#analyze"))
        await app.locator("#analyze").click()
        await app.locator("#result").wait_for(state="visible")
        await wait(1)
        await caption("Résultat", "Feuille saine", "Aucun traitement nécessaire : simple surveillance et prévention.")
        await wait(4)
        await scroll_to(".images", 120)
        await wait(3.5)

        # 1:38 — résultat scientifique
        await page.evaluate("show('card-res')")
        await wait(15)
        # 1:53 — fin
        await page.evaluate("show('card-end')")
        await wait(7)
        end_mono = time.monotonic()

        await cdp.send("Page.stopScreencast")
        await wait(0.3)
        await browser.close()
    log.append(log[-1] + (end_mono - arrival[-1]))   # fin réelle : la dernière image reste affichée jusque-là
    (FRAMES / "timestamps.json").write_text(json.dumps(log))
    print(f"{len(log)} frames, {log[-1] - log[0]:.1f} s")


asyncio.run(main())

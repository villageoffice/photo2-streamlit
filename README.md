# ProScan Studio (Streamlit)

Phone camera photo -> laptop scanner (corners, crisp / colour / B&W scan, multi-page PDF).
Photos travel through the Streamlit server, so no IP address, no .bat file.

## Deploy (Streamlit Community Cloud)
1. Put these files in a GitHub repo (keep the `.streamlit` folder):
   `app.py  scanner.py  inbox.py  requirements.txt  .streamlit/config.toml`
2. https://share.streamlit.io -> **Create app** -> choose the repo, branch, main file **app.py** -> **Deploy**.
3. Open the app on the laptop. Scan the QR on the phone, tap the photo button, take a picture.
   The photo appears on the laptop by itself.

## Run on your own PC instead
    pip install -r requirements.txt
    streamlit run app.py
The QR then uses the PC's LAN address (phone must be on the same Wi-Fi; allow the port in the firewall).
On plain http use the photo button on the phone; the live-camera toggle needs https.

## Notes
- Keep the PC page open while sending; the code belongs to that page.
- Photos stay in server memory only (not saved) and are limited to JPG / PNG, 40 MB.
- If the QR link shows a wrong address, type the real app URL in **App link** (below the QR).
- Streamlit Cloud puts idle apps to sleep; open the link once to wake it.
- The inbox lives in one server process. It works on Streamlit Community Cloud; a multi-replica host would need a shared store.

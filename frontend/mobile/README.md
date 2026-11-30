# DermAI mobile app

Native Android/iOS patient and clinician client built with Expo. It uses the same FastAPI API as the web workspace and supports login, dashboard summaries, image capture or gallery selection, a quality check before analysis, prediction history, case browsing, reports on the web, and the text-only DermAI assistant. It does not upload a selected image to the chatbot.

## Setup

Use Node.js LTS and the Expo SDK version pinned in `package.json`.

```powershell
Copy-Item .env.example .env
# Set EXPO_PUBLIC_API_URL to the reachable backend's /api URL.
npm ci
npm start
```

On an Android emulator, `http://10.0.2.2:8000/api` reaches the host computer's port 8000. On an iOS simulator use `http://127.0.0.1:8000/api`. A physical phone needs an HTTPS API URL or an HTTPS development proxy; the phone cannot use the emulator loopback address.

The API must be running and have a compatible trained checkpoint for skin analysis. Sign in with an existing patient or clinician account. Public registration creates a patient account. The native app intentionally does not offer administrator, researcher, or ML-engineer controls; those roles use the web workspace.

To verify the JavaScript bundle for each native platform before preparing a store build, run `npx expo export --platform android` and `npx expo export --platform ios`. These commands export the app bundle; they do not sign an APK/IPA or submit the app to a store.

## Image workflow

The app requests camera permission only when the camera is opened. The system photo picker is used for gallery selection. Images must be JPG/JPEG or PNG and no larger than the API upload limit (5 MiB by default). Server quality checks run before inference. Poor-quality or user-reported obscured photos must be retaken and cannot be analyzed. Results include the model's Grad-CAM/Grad-CAM++, transformer attention, or saliency visualization when the API provides it. A model label and confidence are presented as screening information, not a diagnosis or clinical severity score.

## Build for device stores

Use Expo Application Services after setting the final application identifiers, API URL, signing credentials, and store accounts. Store credentials and production API keys outside the repository. `app.json` already configures camera/photo permissions and app identifiers for a development build.

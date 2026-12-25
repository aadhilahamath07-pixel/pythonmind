# PythonMind mobile wrapper (experimental)

This folder adds a Capacitor shell for the existing Streamlit deployment. Original Python code is unchanged. Internet is required; inference remains on the hosted server. The local page is a fallback asset, not automatic offline recovery. Remote URL configuration is for development/testing; review store policies and implement appropriate native value, navigation and offline handling before submission.

## Build
Install Node.js 20 or newer and Android Studio with Android SDK (or macOS and Xcode for iOS). From this folder:

```sh
npm install
npx cap add android
npx cap sync android
npx cap open android
```

For iOS on macOS, use `npx cap add ios`, `npx cap sync ios`, and `npx cap open ios`.
Test Streamlit chat, sidebar, WebSocket connection and model generation on a real device. Hosting availability and cold starts affect the app. Generate a signed Android App Bundle in Android Studio for Play Console; use Xcode archive for App Store Connect. Store accounts, icons, privacy disclosures and review are separate requirements.
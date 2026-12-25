# PythonMind Android app shell

This is a Capacitor Android application that loads the existing Streamlit deployment inside the app's native WebView. It should not launch Chrome for the main PythonMind experience.

## Important architecture note

The current PythonMind interface is still the hosted Streamlit web UI. Capacitor packages it as an Android app shell; it does not convert Streamlit widgets into native Android screens. The AI model and inference remain on the hosted server, and an internet connection is required.

For a fully native experience comparable to Spotify, the frontend would need to be rebuilt in a mobile framework such as React Native or Flutter, while retaining the Python backend through APIs.

## Build

Install Node.js 20 or newer and Android Studio with Android SDK:

```sh
npm install
npx cap add android
npx cap sync android
npx cap open android
```

The GitHub Actions workflow generates the Android project and uploads a debug APK. Test on a physical Android device, including chat, Streamlit sidebar, WebSocket connectivity, Android back navigation, external links and network loss.

For Play Store distribution, configure a production signing key, privacy disclosures, app icon and screenshots, then generate a signed Android App Bundle (AAB). Do not publish the debug APK.

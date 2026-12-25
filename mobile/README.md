# PythonMind — Google Play release preparation

This branch prepares the existing Capacitor Android shell for a signed Google Play release. The existing `main` branch and current working APK branch are not changed.

## App architecture and review note

The Android app currently displays the hosted Streamlit application inside a native Capacitor WebView. The Python model and inference remain on the hosted server, so users need an internet connection. This is not yet a fully native Android interface.

Google Play may reject apps that provide only a thin website wrapper or insufficient functionality. Before production submission, verify that the app provides a stable, useful mobile experience, handles navigation and connectivity correctly, has clear ownership/permission for all hosted content, and meets all Play policies. A React Native or Flutter frontend backed by the existing Python API may be a stronger long-term product.

## Android / Play Store target

This branch upgrades Capacitor to 8.x, whose Android target SDK is API 36. Google Play requires API 36 for new apps and updates submitted from August 31, 2026.

## Release signing (required)

Never commit the upload keystore or passwords to Git.

Create an upload keystore locally and keep a secure backup. Then add these repository Actions secrets:

- `ANDROID_KEYSTORE_BASE64`: base64-encoded keystore file
- `ANDROID_KEYSTORE_PASSWORD`: keystore password
- `ANDROID_KEY_ALIAS`: key alias
- `ANDROID_KEY_PASSWORD`: key password

Example to encode a keystore (run locally; do not paste the keystore or passwords into chat):

```bash
base64 -w 0 pythonmind-upload-key.jks
```

Copy the output into the GitHub secret `ANDROID_KEYSTORE_BASE64`. Add the other three secrets separately. Keep the original keystore and passwords safe; losing the upload key can complicate future updates.

Once all four secrets exist, run the **PythonMind Android Release** workflow from the `play-store-release` branch. It creates a signed Android App Bundle (.aab) and uploads it as the `pythonmind-play-store-aab` artifact.

## Build

The workflow runs Node.js 22, generates the Android project with Capacitor 8, verifies the SDK configuration, signs the release, and builds `bundleRelease`.

## Play Console checklist

1. Create and verify a Google Play developer account.
2. Create the app with package name `com.pythonmind.app`. Package names are permanent.
3. Complete the store listing, app access instructions, content rating, target audience, Data safety form, privacy policy, and other declarations truthfully.
4. Upload the signed AAB to internal testing first.
5. Complete closed testing if required by the account's testing eligibility.
6. Review Play Console pre-launch reports and policy feedback before applying for production.

Do not claim the app is published until Google approves and the production release is rolled out.

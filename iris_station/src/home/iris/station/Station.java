package home.iris.station;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.webkit.ConsoleMessage;
import android.webkit.PermissionRequest;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.TextView;

/**
 * The assistant's page, full screen, kept loaded.
 *
 * The page does its own reconnecting once it is running. What it cannot do is
 * recover from never having loaded: a browser that opened while the agent was
 * down sits on its own error page forever. That, the microphone permission
 * and staying in front are this class's whole job.
 *
 * Set up over ADB, so the page's secret address never lives in this code:
 *   am start -n home.iris.station/.Station --es url 'https://…'
 *   am start -n home.iris.station/.Station --ez reload true
 */
public class Station extends Activity {
    private static final String TAG = "IrisStation";
    private static final int MIC_REQUEST = 1;
    private static final long FIRST_RETRY_MS = 5_000;
    private static final long LONGEST_RETRY_MS = 60_000;

    // Home and an explicit start land in different tasks even with singleTask,
    // and two pages for one station take the session from each other every
    // couple of seconds. The newest copy is the one in front, so it stays.
    private static Station current;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable retry = this::load;
    private FrameLayout root;
    private WebView web;
    private TextView banner;
    private String url;
    private boolean failedThisLoad;
    private long retryMs = FIRST_RETRY_MS;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        if (current != null && current != this) {
            Log.i(TAG, "a second copy started; closing the older one");
            current.retire();
        }
        current = this;
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        setShowWhenLocked(true);
        setTurnScreenOn(true);
        WebView.setWebContentsDebuggingEnabled(true);

        root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);
        banner = new TextView(this);
        banner.setTextColor(Color.WHITE);
        banner.setTextSize(20);
        banner.setGravity(Gravity.CENTER);
        banner.setPadding(48, 48, 48, 48);
        banner.setBackgroundColor(Color.argb(220, 0, 0, 0));
        setContentView(root);
        newWebView();
        root.addView(banner, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED
                || checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(
                    new String[] {Manifest.permission.RECORD_AUDIO, Manifest.permission.CAMERA}, MIC_REQUEST);
        }
        configure(getIntent());
        load();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        if (configure(intent) || intent.getBooleanExtra("reload", false)) {
            load();
        }
    }

    /** Takes a new page address from the intent. Returns whether it changed. */
    private boolean configure(Intent intent) {
        String given = intent.getStringExtra("url");
        if (given == null || given.isEmpty()) return false;
        Uri next = Uri.parse(given);
        if (!"https".equals(next.getScheme()) || next.getHost() == null) {
            Log.w(TAG, "ignoring a page address that is not https");
            return false;
        }
        // Exported, because Home has to be able to start it, so any app on the
        // device could send this. Once set up, only the same host is accepted.
        String current = prefs().getString("url", null);
        if (current != null && !next.getHost().equals(Uri.parse(current).getHost())) {
            Log.w(TAG, "ignoring a page address on a different host");
            return false;
        }
        prefs().edit().putString("url", given).apply();
        return !given.equals(current);
    }

    private SharedPreferences prefs() {
        return getSharedPreferences("station", MODE_PRIVATE);
    }

    private void load() {
        handler.removeCallbacks(retry);
        if (web == null) return;  // retired
        url = prefs().getString("url", null);
        if (url == null) {
            show("Not set up yet.\n\nadb shell am start -n home.iris.station/.Station --es url <page address>");
            return;
        }
        Log.i(TAG, "loading the page");
        // Cleared here rather than in onPageStarted: an HTTP error arrives
        // before the page starts, and would be forgotten.
        failedThisLoad = false;
        web.loadUrl(url);
    }

    private void newWebView() {
        if (web != null) {
            root.removeView(web);
            web.destroy();
        }
        web = new WebView(this);
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        settings.setTextZoom(100);
        settings.setUserAgentString(settings.getUserAgentString() + " IrisStation/1");
        web.setWebChromeClient(new Chrome());
        web.setWebViewClient(new Client());
        root.addView(web, 0, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
    }

    private boolean ours(Uri uri) {
        return url != null && uri != null && uri.getHost() != null
                && uri.getHost().equals(Uri.parse(url).getHost());
    }

    private void failed(String why) {
        failedThisLoad = true;
        long wait = retryMs;
        retryMs = Math.min(retryMs * 2, LONGEST_RETRY_MS);
        Log.w(TAG, why + "; retrying in " + wait / 1000 + " s");
        show("Can't reach the assistant (" + why + ").\nTrying again in " + wait / 1000 + " seconds.");
        handler.removeCallbacks(retry);
        handler.postDelayed(retry, wait);
    }

    private void show(String text) {
        banner.setText(text);
        banner.setVisibility(View.VISIBLE);
    }

    private class Client extends WebViewClient {
        @Override
        public void onPageFinished(WebView view, String address) {
            if (failedThisLoad) return;
            retryMs = FIRST_RETRY_MS;
            banner.setVisibility(View.GONE);
            Log.i(TAG, "page loaded");
        }

        @Override
        public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
            if (request.isForMainFrame()) failed(String.valueOf(error.getDescription()));
        }

        @Override
        public void onReceivedHttpError(WebView view, WebResourceRequest request, WebResourceResponse response) {
            if (request.isForMainFrame() && response.getStatusCode() >= 400) {
                failed("HTTP " + response.getStatusCode());
            }
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            return !ours(request.getUrl());  // nowhere else to go from here
        }

        @Override
        public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
            Log.w(TAG, "the page's renderer died (crash=" + detail.didCrash() + "); starting again");
            newWebView();
            load();
            return true;
        }
    }

    private class Chrome extends WebChromeClient {
        @Override
        public void onPermissionRequest(PermissionRequest request) {
            boolean allowed = true;
            for (String resource : request.getResources()) {
                allowed &= PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(resource)
                        || PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(resource);
            }
            if (ours(request.getOrigin()) && allowed) {
                request.grant(request.getResources());
            } else {
                Log.w(TAG, "denied " + String.join(",", request.getResources()) + " to " + request.getOrigin());
                request.deny();
            }
        }

        @Override
        public boolean onConsoleMessage(ConsoleMessage message) {
            Log.i(TAG, "page: " + message.message());
            return true;
        }
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) immersive();
    }

    @SuppressWarnings("deprecation")  // WindowInsetsController is API 30; the S9 is 29
    private void immersive() {
        getWindow().getDecorView().setSystemUiVisibility(
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                        | View.SYSTEM_UI_FLAG_FULLSCREEN
                        | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                        | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
    }

    @Override
    public void onBackPressed() {
        // Nothing behind the page to go back to.
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        if (code == MIC_REQUEST) load();  // the page asks for the microphone on load
    }

    /** Close this copy's page at once, so its connection is gone before the new one connects. */
    private void retire() {
        handler.removeCallbacks(retry);
        if (web != null) {
            root.removeView(web);
            web.destroy();
            web = null;
        }
        finishAndRemoveTask();
    }

    @Override
    protected void onDestroy() {
        handler.removeCallbacks(retry);
        if (web != null) web.destroy();
        if (current == this) current = null;
        super.onDestroy();
    }
}

package com.example.humancreatormobile

import android.annotation.SuppressLint
import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.webkit.CookieManager
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

/** Local-only remote screen: the Windows PC remains the reconstruction host. */
class MainActivity : Activity() {
    private lateinit var strip: TextView
    private lateinit var status: TextView
    private lateinit var address: EditText
    private lateinit var code: EditText
    private lateinit var connect: Button
    private lateinit var setup: LinearLayout
    private lateinit var web: WebView
    private var chooser: ValueCallback<Array<Uri>>? = null
    private var baseUrl: String? = null
    private var discovery: NsdManager.DiscoveryListener? = null
    private val ui = Handler(Looper.getMainLooper())
    private val prefs by lazy { getSharedPreferences("bridge", MODE_PRIVATE) }
    private val heartbeat = object : Runnable {
        override fun run() { baseUrl?.let(::verifyHealth); ui.postDelayed(this, 5000) }
    }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        makeLayout()
        baseUrl = state?.getString("baseUrl") ?: prefs.getString("lastBridge", null)
        address.setText(baseUrl?.removePrefix("http://") ?: "")
        startDiscovery()
        baseUrl?.let { verifyBridge(it, false) }
        ui.post(heartbeat)
    }

    override fun onSaveInstanceState(out: Bundle) { out.putString("baseUrl", baseUrl); super.onSaveInstanceState(out) }
    override fun onDestroy() { discovery?.let { runCatching { getSystemService(NsdManager::class.java).stopServiceDiscovery(it) } }; ui.removeCallbacksAndMessages(null); web.destroy(); super.onDestroy() }

    private fun makeLayout() {
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setBackgroundColor(Color.rgb(8, 17, 24)); setPadding(0, dp(28), 0, 0) }
        strip = TextView(this).apply { setPadding(28, 18, 28, 18); text = "Searching for your HumanCreator PC…"; setTextColor(Color.WHITE); setBackgroundColor(Color.rgb(29, 75, 63)); visibility = View.GONE }
        setup = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(36, 42, 36, 24) }
        val title = TextView(this).apply { text = "HumanCreator Mobile"; textSize = 28f; setTextColor(Color.WHITE) }
        status = TextView(this).apply { text = "Searching for a PC on this Wi‑Fi or hotspot…"; textSize = 16f; setTextColor(Color.rgb(195, 214, 222)); setPadding(0, 16, 0, 24) }
        address = EditText(this).apply { hint = "PC address, e.g. 192.168.1.20:7863"; setTextColor(Color.WHITE); setHintTextColor(Color.GRAY) }
        code = EditText(this).apply { hint = "Six-digit pairing code shown on the PC"; inputType = 2; setTextColor(Color.WHITE); setHintTextColor(Color.GRAY); setPadding(0, 22, 0, 22) }
        connect = Button(this).apply { text = "Connect to PC"; isEnabled = false }
        val scan = Button(this).apply { text = "Scan again" }
        val help = TextView(this).apply { text = "Both devices must use the same Wi‑Fi or phone hotspot. If scanning does not find the PC, enter the address printed by run_android_bridge.bat."; textSize = 13f; setTextColor(Color.rgb(159, 185, 195)); setPadding(0, 22, 0, 0) }
        val watcher = object : TextWatcher { override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit; override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) { connect.isEnabled = code.text.length == 6 && address.text.isNotBlank() }; override fun afterTextChanged(s: Editable?) = Unit }
        address.addTextChangedListener(watcher); code.addTextChangedListener(watcher)
        connect.setOnClickListener { normalise(address.text.toString())?.let { pair(it, code.text.toString()) } ?: run { status.text = "Use a local PC address (for example 192.168.x.x:port), not an internet address." } }
        scan.setOnClickListener { startDiscovery() }
        setup.addView(title); setup.addView(status); setup.addView(address); setup.addView(code); setup.addView(connect); setup.addView(scan); setup.addView(help)
        web = WebView(this).apply { setBackgroundColor(Color.rgb(8, 17, 24)) }
        root.addView(strip); root.addView(setup); root.addView(web, LinearLayout.LayoutParams(-1, 0, 1f)); setContentView(root)
        configureWeb()
    }

    @SuppressLint("SetJavaScriptEnabled")
    private fun configureWeb() {
        web.settings.apply { javaScriptEnabled = true; domStorageEnabled = true; databaseEnabled = true; allowFileAccess = false; mediaPlaybackRequiresUserGesture = true; cacheMode = WebSettings.LOAD_DEFAULT }
        web.setLayerType(View.LAYER_TYPE_HARDWARE, null)
        web.webChromeClient = object : WebChromeClient() {
            override fun onShowFileChooser(v: WebView, cb: ValueCallback<Array<Uri>>, p: FileChooserParams): Boolean {
                chooser?.onReceiveValue(null); chooser = cb
                val choose = Intent(Intent.ACTION_OPEN_DOCUMENT).apply { type = "image/*"; putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true); addCategory(Intent.CATEGORY_OPENABLE) }
                startActivityForResult(Intent.createChooser(choose, "Choose person photographs"), 42); return true
            }
        }
        web.webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(v: WebView, r: WebResourceRequest): Boolean { val expected = baseUrl?.let(Uri::parse); return expected == null || r.url.host != expected.host || r.url.port != expected.port }
            override fun onRenderProcessGone(v: WebView, detail: android.webkit.RenderProcessGoneDetail): Boolean { strip.text = "Viewer restarted. Tap Connect to reopen your saved model."; strip.visibility = View.VISIBLE; return true }
        }
    }

    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        super.onActivityResult(request, result, data); if (request != 42) return
        val values = if (result == RESULT_OK && data != null) data.clipData?.let { clips -> Array(clips.itemCount) { clips.getItemAt(it).uri } } ?: data.data?.let { arrayOf(it) } else null
        chooser?.onReceiveValue(values); chooser = null
    }

    private fun startDiscovery() {
        discovery?.let { runCatching { getSystemService(NsdManager::class.java).stopServiceDiscovery(it) } }
        status.text = "Searching for a PC on this Wi‑Fi or hotspot…"
        val manager = getSystemService(NsdManager::class.java)
        discovery = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(type: String) = Unit
            override fun onServiceFound(s: NsdServiceInfo) { if (s.serviceType == "_humancreator._tcp") manager.resolveService(s, resolver(manager)) }
            override fun onServiceLost(s: NsdServiceInfo) = Unit
            override fun onDiscoveryStopped(type: String) = Unit
            override fun onStartDiscoveryFailed(type: String, error: Int) { status.text = "Automatic discovery is unavailable. Enter the PC address from the bridge window." }
            override fun onStopDiscoveryFailed(type: String, error: Int) = Unit
        }
        runCatching { manager.discoverServices("_humancreator._tcp", NsdManager.PROTOCOL_DNS_SD, discovery) }.onFailure { status.text = "Automatic discovery is unavailable. Enter the PC address from the bridge window." }
    }

    private fun resolver(manager: NsdManager) = object : NsdManager.ResolveListener {
        override fun onResolveFailed(s: NsdServiceInfo, error: Int) = Unit
        override fun onServiceResolved(s: NsdServiceInfo) { val host = s.host?.hostAddress ?: return; val found = "http://$host:${s.port}"; ui.post { address.setText(found.removePrefix("http://")); status.text = "PC found: ${s.serviceName}. Enter the code shown on the PC."; verifyBridge(found, false) }; discovery?.let { runCatching { manager.stopServiceDiscovery(it) } } }
    }

    private fun normalise(value: String): String? {
        val raw = value.trim().removePrefix("http://").removeSuffix("/"); val host = raw.substringBefore(':').lowercase()
        val local = host == "10.0.2.2" || host.endsWith(".local") || host.startsWith("192.168.") || host.startsWith("10.") || host.startsWith("169.254.") || host.matches(Regex("172\\.(1[6-9]|2[0-9]|3[0-1])\\..*"))
        return if (local && raw.contains(':')) "http://$raw" else null
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun verifyBridge(base: String, reveal: Boolean) = thread {
        try { if (!json("$base/api/mobile/status").optBoolean("ready")) error("The PC is not in Mobile Bridge mode"); ui.post { status.text = "PC found. Enter the six-digit code shown in the bridge window."; address.setText(base.removePrefix("http://")); if (reveal) setup.visibility = View.VISIBLE } }
        catch (_: Exception) { ui.post { status.text = "Connection lost or bridge not available. Check the PC bridge, Wi‑Fi, or address."; if (reveal) setup.visibility = View.VISIBLE } }
    }

    private fun pair(base: String, pairing: String) = thread {
        ui.post { status.text = "Pairing with PC…"; connect.isEnabled = false }
        try {
            val c = URL("$base/api/mobile/pair").openConnection() as HttpURLConnection; c.requestMethod = "POST"; c.doOutput = true; c.setRequestProperty("Content-Type", "application/json")
            c.outputStream.use { it.write("{\"code\":\"$pairing\"}".toByteArray()) }
            if (c.responseCode !in 200..299) error("Incorrect code or too many attempts")
            c.getHeaderField("Set-Cookie")?.substringBefore(';')?.let { CookieManager.getInstance().setCookie(base, it) } ?: error("Pairing cookie missing")
            CookieManager.getInstance().flush(); prefs.edit().putString("lastBridge", base).apply(); baseUrl = base; ui.post { openApp(base) }
        } catch (e: Exception) { ui.post { status.text = "Could not pair: ${e.message}. Confirm the code and try again."; connect.isEnabled = true } }
    }

    private fun openApp(base: String) { setup.visibility = View.GONE; strip.text = "Connected to your PC • reconstruction stays on the PC"; strip.visibility = View.VISIBLE; web.loadUrl("$base/?client=android") }
    private fun verifyHealth(base: String) = thread { val up = runCatching { json("$base/api/health"); true }.getOrDefault(false); ui.post { if (!up) { strip.text = "Connection lost. The PC may still be creating your model; retrying…"; strip.visibility = View.VISIBLE } else if (setup.visibility != View.VISIBLE) { strip.text = "Connected to your PC • reconstruction stays on the PC"; strip.visibility = View.VISIBLE } } }
    private fun json(url: String): JSONObject { val c = URL(url).openConnection() as HttpURLConnection; c.connectTimeout = 3000; c.readTimeout = 3000; if (c.responseCode !in 200..299) error("HTTP ${c.responseCode}"); return c.inputStream.bufferedReader().use { JSONObject(it.readText()) } }
}

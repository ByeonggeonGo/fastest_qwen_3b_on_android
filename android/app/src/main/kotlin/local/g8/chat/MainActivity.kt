package local.g8.chat

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.os.Process
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

class MainActivity : Activity(), Engine.Listener {
    private lateinit var scroll: ScrollView
    private lateinit var messages: LinearLayout
    private lateinit var input: EditText
    private lateinit var send: Button
    private lateinit var newChat: Button
    private var answer: TextView? = null

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        setContentView(R.layout.main)
        scroll = findViewById(R.id.scroll)
        messages = findViewById(R.id.messages)
        input = findViewById(R.id.input)
        send = findViewById(R.id.send)
        newChat = findViewById(R.id.new_chat)

        send.setOnClickListener { if (answer == null) ask(input.text.toString().trim()) else Engine.stop() }
        newChat.setOnClickListener { clear() }
        Engine.listener = this
        clear()
        intent.getStringExtra("ask")?.let(::ask)
    }

    override fun onDestroy() {
        if (Engine.listener === this) Engine.listener = null
        Engine.stop()
        super.onDestroy()
    }

    private fun clear() {
        messages.removeAllViews()
        Engine.reset()
    }

    private fun ask(question: String) {
        if (question.isEmpty()) return
        input.text.clear()
        addMessage(question, mine = true)
        answer = addMessage("…", mine = false)
        setBusy(true)
        Engine.ask(question)
    }

    override fun onText(text: String) {
        val view = answer ?: return
        if (view.tag == null) {
            view.tag = true
            view.text = ""
            Log.i("g8", "first text ${SystemClock.elapsedRealtime() - Process.getStartElapsedRealtime()} ms after launch")
        }
        view.append(text)
        scrollDown(force = false)
    }

    override fun onDone(tokens: Int, firstSeconds: Float, tokensPerSecond: Float) {
        if (answer?.tag == null) answer?.text = ""
        finish("첫 글자 %.1f초 · %d토큰 · %.1f tok/s".format(firstSeconds, tokens, tokensPerSecond))
    }

    override fun onError(message: String) = if (answer != null) finish(message) else addNote(message)

    private fun finish(note: String) {
        if (answer == null) return
        answer = null
        addNote(note)
        setBusy(false)
    }

    private fun setBusy(busy: Boolean) {
        send.setText(if (busy) R.string.stop else R.string.send)
        newChat.isEnabled = !busy
        scroll.keepScreenOn = busy
    }

    private fun addNote(text: String) {
        addMessage(text, mine = false).apply {
            textSize = 12f
            setTextColor(Color.GRAY)
        }
    }

    private fun addMessage(text: String, mine: Boolean): TextView {
        val dp = resources.displayMetrics.density
        val view = TextView(this)
        view.text = text
        view.textSize = 16f
        view.setTextColor(Color.BLACK)
        view.setTextIsSelectable(true)
        val pad = (10 * dp).toInt()
        view.setPadding(pad, pad / 2, pad, pad / 2)
        if (mine) view.setBackgroundColor(0xFFDCE8FF.toInt())
        val params = LinearLayout.LayoutParams(-2, -2)
        params.gravity = if (mine) Gravity.END else Gravity.START
        params.topMargin = if (mine) pad else 0
        messages.addView(view, params)
        scrollDown(force = true)
        return view
    }

    private fun scrollDown(force: Boolean) {
        val nearBottom = scroll.scrollY + scroll.height >= messages.height - 80 * resources.displayMetrics.density
        if (force || nearBottom) scroll.post { scroll.scrollTo(0, messages.height) }
    }
}

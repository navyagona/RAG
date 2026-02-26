import { useState } from 'react'
import './index.css'

function App() {
  const [query, setQuery] = useState('')
  const [messages, setMessages] = useState([])
  const [mode, setMode] = useState('scratch')
  const [loading, setLoading] = useState(false)
  const [file, setFile] = useState(null)
  const [uploadStatus, setUploadStatus] = useState('')

  const handleFileUpload = async (e) => {
    const selectedFile = e.target.files[0]
    if (!selectedFile) return
    setFile(selectedFile)
    setUploadStatus('Uploading...')

    const formData = new FormData()
    formData.append('file', selectedFile)

    try {
      const response = await fetch('http://localhost:8000/upload', {
        method: 'POST',
        body: formData
      })
      const data = await response.json()
      if (response.ok) {
        setUploadStatus('PDF loaded successfully!')
        setMessages(prev => [...prev, { role: 'bot', content: `System: ${selectedFile.name} has been processed and added to the knowledge base.` }])
      } else {
        setUploadStatus(`Error: ${data.detail}`)
      }
    } catch (error) {
      setUploadStatus('Upload failed.')
    }
  }

  const handleSend = async () => {
    if (!query.trim()) return

    const userMsg = { role: 'user', content: query }
    setMessages(prev => [...prev, userMsg])
    const currentQuery = query
    setQuery('')
    setLoading(true)

    try {
      const response = await fetch('http://localhost:8000/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: currentQuery, mode })
      })

      const data = await response.json()
      const botMsg = { role: 'bot', content: data.answer }
      setMessages(prev => [...prev, botMsg])
    } catch (error) {
      console.error('Error:', error)
      setMessages(prev => [...prev, { role: 'bot', content: 'Error: Could not reach backend.' }])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="container">
      <header>
        <h1>Multi-RAG Explorer</h1>
        <p style={{ color: 'var(--text-muted)' }}>Explore RAG implementations with Hugging Face</p>
      </header>

      <div className="controls">
        {['scratch', 'langchain', 'llamaindex'].map(m => (
          <button
            key={m}
            className={`mode-btn ${mode === m ? 'active' : ''}`}
            onClick={() => setMode(m)}
          >
            {m.charAt(0).toUpperCase() + m.slice(1)}
          </button>
        ))}
      </div>

      <div className="upload-section">
        <label className="upload-label">
          <span>{file ? file.name : 'Upload PDF for Analysis'}</span>
          <input type="file" accept=".pdf" onChange={handleFileUpload} hidden />
        </label>
        {uploadStatus && <span className="upload-status">{uploadStatus}</span>}
      </div>

      <div className="chat-box">
        {messages.length === 0 && (
          <p style={{ textAlign: 'center', color: 'var(--text-muted)', marginTop: '20px' }}>
            Ask anything about the knowledge base...
          </p>
        )}
        {messages.map((msg, i) => (
          <div key={i} className={`message ${msg.role}-msg`}>
            {msg.content}
          </div>
        ))}
        {loading && <div className="loading">Processing with {mode}...</div>}
      </div>

      <div className="input-area">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Type your question..."
          onKeyDown={(e) => e.key === 'Enter' && handleSend()}
        />
        <button className="send-btn" onClick={handleSend} disabled={loading}>
          Send
        </button>
      </div>
    </div>
  )
}

export default App

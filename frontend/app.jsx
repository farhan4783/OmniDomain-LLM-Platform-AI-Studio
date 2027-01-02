const { useState, useEffect, useRef, useMemo } = React;

// API Base URL - Uses current window origin if served by FastAPI or defaults to http://localhost:8000
const API_BASE = window.location.origin.includes(':8000') || window.location.origin.includes(':3000') || window.location.origin.includes(':5173')
  ? (window.location.port === '8000' ? '' : 'http://localhost:8000')
  : 'http://localhost:8000';

// ==========================================
// Reusable Markdown & Syntax Highlighting Component
// ==========================================
function MarkdownRenderer({ content, onCitationClick }) {
  const containerRef = useRef(null);

  useEffect(() => {
    if (window.hljs && containerRef.current) {
      containerRef.current.querySelectorAll('pre code').forEach((block) => {
        window.hljs.highlightElement(block);
      });
    }
  }, [content]);

  const rawHtml = useMemo(() => {
    if (!content) return '';
    let html = '';
    if (window.marked) {
      try {
        html = window.marked.parse(content);
      } catch (e) {
        console.error("Markdown parse error:", e);
        html = content.replace(/\n/g, '<br/>');
      }
    } else {
      html = content.replace(/\n/g, '<br/>');
    }
    if (onCitationClick) {
      // Turn inline [1], [2] markers outside HTML tags into clickable source badges
      html = html.replace(/\[(\d{1,2})\](?![^<]*>|[^<]*<\/code>|[^<]*<\/pre>)/g, (match, num) =>
        `<button type="button" data-cite-idx="${num}" style="display:inline-flex;align-items:center;padding:0.05rem 0.4rem;margin:0 0.15rem;border-radius:6px;background:rgba(56,189,248,0.18);color:#38bdf8;border:1px solid rgba(56,189,248,0.45);font-size:0.75rem;font-weight:600;cursor:pointer;">[${num}]</button>`
      );
    }
    return html;
  }, [content, Boolean(onCitationClick)]);

  const handleClick = (e) => {
    if (!onCitationClick) return;
    const btn = e.target.closest('[data-cite-idx]');
    if (btn) {
      onCitationClick(parseInt(btn.getAttribute('data-cite-idx'), 10));
    }
  };

  return (
    <div 
      ref={containerRef}
      className="markdown-body-custom"
      onClick={handleClick}
      dangerouslySetInnerHTML={{ __html: rawHtml }}
    />
  );
}

// ==========================================
// Root Application
// ==========================================
function App() {
  const [activeTab, setActiveTab] = useState('generator');
  const [backendStatus, setBackendStatus] = useState({ online: false, device: 'unknown', modelLoaded: false });
  const [modelInfo, setModelInfo] = useState(null);
  const [selectedTopicFromExplorer, setSelectedTopicFromExplorer] = useState(null);
  const [domains, setDomains] = useState([]);
  const [activeDomain, setActiveDomain] = useState('webdev');

  // Check backend health & fetch available domains
  const checkHealth = async () => {
    try {
      const res = await fetch(`${API_BASE}/health`);
      if (res.ok) {
        const data = await res.json();
        setBackendStatus({ online: true, device: data.device, modelLoaded: data.model_loaded });
        
        if (data.model_loaded) {
          const infoRes = await fetch(`${API_BASE}/model-info`);
          if (infoRes.ok) {
            const infoData = await infoRes.json();
            setModelInfo(infoData);
          }
        }
      } else {
        setBackendStatus({ online: false, device: 'offline', modelLoaded: false });
      }
    } catch (e) {
      setBackendStatus({ online: false, device: 'offline', modelLoaded: false });
    }
  };

  const fetchDomains = async () => {
    try {
      const res = await fetch(`${API_BASE}/domains`);
      if (res.ok) {
        const data = await res.json();
        if (data.domains && data.domains.length > 0) {
          setDomains(data.domains);
          if (data.active_domain) setActiveDomain(data.active_domain);
        }
      }
    } catch (e) {
      console.log("Domain fetch fallback notice");
    }
  };

  const handleSelectDomain = async (domainId) => {
    try {
      setActiveDomain(domainId);
      await fetch(`${API_BASE}/domains/select`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ domain_id: domainId })
      });
    } catch (e) {
      console.error("Error switching domain:", e);
    }
  };

  useEffect(() => {
    checkHealth();
    fetchDomains();
    const interval = setInterval(checkHealth, 4000);
    return () => clearInterval(interval);
  }, []);

  const handleSelectTopic = (topicName) => {
    setSelectedTopicFromExplorer(topicName);
    setActiveTab('generator');
  };

  const activeDomainObj = activeDomain === 'auto'
    ? { id: 'auto', name: 'Auto-Route (Multi-Domain)', icon: '✨' }
    : (domains.find(d => d.id === activeDomain) || { id: 'webdev', name: 'Web Development', icon: '⚡' });

  return (
    <div className="app-container">
      {/* Header Bar */}
      <header className="header">
        <div className="brand-group">
          <div className="logo-icon">{activeDomainObj.icon || '⚡'}</div>
          <div>
            <div className="brand-title">OmniDomain AI</div>
          </div>
          <span className="brand-badge">GQA + DoRA + RAG</span>

          {/* Domain Switcher */}
          {domains.length > 0 && (
            <div style={{ marginLeft: '1rem', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <select 
                value={activeDomain}
                onChange={(e) => handleSelectDomain(e.target.value)}
                style={{
                  background: 'rgba(30, 41, 59, 0.85)',
                  color: '#38bdf8',
                  border: '1px solid rgba(56, 189, 248, 0.4)',
                  borderRadius: '8px',
                  padding: '5px 10px',
                  fontSize: '0.85rem',
                  fontWeight: '600',
                  cursor: 'pointer',
                  outline: 'none'
                }}
              >
                <option value="auto" style={{ background: '#0f172a', color: '#a78bfa' }}>
                  ✨ Auto-Route (Multi-Domain Blend)
                </option>
                {domains.map(d => (
                  <option key={d.id} value={d.id} style={{ background: '#0f172a', color: '#f8fafc' }}>
                    {d.icon} {d.name} {d.has_adapter ? `[${(d.adapter_mode || 'LoRA').toUpperCase()}]` : ''}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        {/* Navigation Tabs */}
        <nav className="nav-tabs">
          <button 
            className={`nav-btn ${activeTab === 'generator' ? 'active' : ''}`}
            onClick={() => setActiveTab('generator')}
          >
            <span>🎴</span> Cards
          </button>
          <button 
            className={`nav-btn ${activeTab === 'topics' ? 'active' : ''}`}
            onClick={() => setActiveTab('topics')}
          >
            <span>📚</span> Topics
          </button>
          <button 
            className={`nav-btn ${activeTab === 'playground' ? 'active' : ''}`}
            onClick={() => setActiveTab('playground')}
          >
            <span>💻</span> Playground
          </button>
          <button 
            className={`nav-btn ${activeTab === 'studio' ? 'active' : ''}`}
            onClick={() => setActiveTab('studio')}
          >
            <span>🧩</span> Domain Studio
          </button>
          <button 
            className={`nav-btn ${activeTab === 'diagnostics' ? 'active' : ''}`}
            onClick={() => setActiveTab('diagnostics')}
          >
            <span>⚙️</span> Diagnostics
          </button>
        </nav>

        {/* Backend Status Indicator */}
        <div className="status-badge" title={backendStatus.online ? `Connected to ${API_BASE || 'FastAPI Server'}` : 'FastAPI Server Not Reachable'}>
          <span className={`status-dot ${backendStatus.online ? 'online' : 'offline'}`}></span>
          <span>{backendStatus.online ? `API Online (${backendStatus.device.toUpperCase()})` : 'API Disconnected'}</span>
        </div>
      </header>

      {/* Main Content */}
      <main className="main-content">
        {activeTab === 'generator' && (
          <CardGeneratorView 
            initialTopic={selectedTopicFromExplorer} 
            isOnline={backendStatus.online}
            activeDomain={activeDomain}
            activeDomainObj={activeDomainObj}
          />
        )}
        {activeTab === 'topics' && (
          <TopicExplorerView 
            onSelectTopic={handleSelectTopic}
            activeDomain={activeDomain === 'auto' ? 'webdev' : activeDomain}
            activeDomainObj={activeDomainObj}
          />
        )}
        {activeTab === 'playground' && (
          <PlaygroundView isOnline={backendStatus.online} activeDomain={activeDomain} />
        )}
        {activeTab === 'studio' && (
          <DomainStudioView domains={domains} onRefreshDomains={fetchDomains} onSelectDomain={handleSelectDomain} />
        )}
        {activeTab === 'diagnostics' && (
          <DiagnosticsView backendStatus={backendStatus} modelInfo={modelInfo} />
        )}
      </main>
    </div>
  );
}

// ==========================================
// 1. Card Generator View
// ==========================================
function CardGeneratorView({ initialTopic, isOnline, activeDomain = 'webdev', activeDomainObj }) {
  const domainPresets = {
    auto: ["HIPAA Compliant Patient REST API", "Algorithmic Trading Risk & SQLi Defense", "Type 2 Diabetes Clinical Protocol", "Eigenvalues & PCA"],
    webdev: ["React Hooks", "CSS Flexbox", "JavaScript Promises", "FastAPI Dependency Injection", "Docker Multi-Stage", "PostgreSQL Indexing"],
    medical: ["Type 2 Diabetes Mellitus Management", "Hypertension Crisis & Management", "Asthma Exacerbation Protocols", "Sepsis 1-Hour Bundle"],
    legal: ["Indemnification & Limitation of Liability", "HIPAA Cloud Compliance", "GDPR Data Subject Rights", "Non-Compete Enforceability"],
    finance: ["Discounted Cash Flow (DCF) Valuation", "Value at Risk (VaR)", "DuPont 3-Step Analysis", "Sharpe Ratio"],
    cybersecurity: ["SQL Injection (SQLi) Defense", "Cross-Site Scripting (XSS) & CSP", "Zero-Trust Architecture", "API BOLA & JWT Hardening"],
    edtech: ["Fundamental Theorem of Calculus", "Eigenvalues and Eigenvectors", "Big-O Asymptotic Complexity", "Mathematical Limits"]
  };

  const presetTopics = domainPresets[activeDomain] || domainPresets.webdev;
  const [topic, setTopic] = useState(initialTopic || presetTopics[0]);
  const [cardType, setCardType] = useState('concept');
  const [temperature, setTemperature] = useState(0.7);
  const [maxLength, setMaxLength] = useState(384);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [generatedCard, setGeneratedCard] = useState(null);
  const [history, setHistory] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem('omni_cards_history') || '[]');
    } catch {
      return [];
    }
  });

  useEffect(() => {
    if (initialTopic) {
      setTopic(initialTopic);
    } else if (presetTopics && presetTopics.length > 0) {
      setTopic(presetTopics[0]);
    }
  }, [initialTopic, activeDomain]);

  const handleGenerate = async (e) => {
    if (e) e.preventDefault();
    if (!topic.trim()) return;

    setLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_BASE}/generate-card`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          topic: topic.trim(),
          domain_id: activeDomain,
          card_type: cardType,
          max_length: parseInt(maxLength),
          temperature: parseFloat(temperature),
        }),
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || `Server error: ${response.status}`);
      }

      const card = await response.json();
      setGeneratedCard(card);

      // Save to history
      const newHistory = [card, ...history.filter(h => h.topic !== card.topic || h.type !== card.type)].slice(0, 10);
      setHistory(newHistory);
      localStorage.setItem('omni_cards_history', JSON.stringify(newHistory));
    } catch (err) {
      setError(err.message || "Failed to generate knowledge card.");
    } finally {
      setLoading(false);
    }
  };

  const copyToClipboard = (text) => {
    navigator.clipboard.writeText(text);
    alert("Copied to clipboard!");
  };

  const downloadMarkdown = () => {
    if (!generatedCard) return;
    const md = `# ${generatedCard.title}\n\n**Topic:** ${generatedCard.topic}  \n**Type:** ${generatedCard.type}\n\n${generatedCard.content}`;
    const blob = new Blob([md], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${generatedCard.topic.toLowerCase().replace(/\s+/g, '_')}_card.md`;
    a.click();
  };

  return (
    <div>
      <div className="hero">
        <h1 className="hero-title">Synthesize Web Dev Knowledge Cards</h1>
        <p className="hero-subtitle">
          Generate structured, educational cards powered by a custom Transformer LLM specialized in modern full-stack web development.
        </p>
      </div>

      <div className="generator-layout">
        {/* Controls Panel */}
        <div className="glass-panel">
          <h2 className="panel-title"><span>⚙️</span> Card Configuration</h2>
          <form onSubmit={handleGenerate}>
            <div className="form-group">
              <label className="form-label">Subject / Topic</label>
              <input 
                type="text" 
                className="form-input" 
                placeholder="e.g. React Hooks, CSS Grid, Express"
                value={topic}
                onChange={(e) => setTopic(e.target.value)}
                required
              />
              <div className="topic-pills">
                {presetTopics.map((p) => (
                  <button 
                    type="button" 
                    key={p} 
                    className="topic-pill"
                    onClick={() => setTopic(p)}
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>

            <div className="form-group">
              <label className="form-label">Card Type</label>
              <select 
                className="form-select"
                value={cardType}
                onChange={(e) => setCardType(e.target.value)}
              >
                <option value="concept">Core Concept & Explanation</option>
                <option value="code_example">Detailed Code Implementation</option>
                <option value="tutorial">Step-by-Step Guide</option>
                <option value="best_practices">Best Practices & Pitfalls</option>
                <option value="use_cases">Real-World Use Cases</option>
              </select>
            </div>

            <div className="form-group">
              <div className="slider-group">
                <label className="form-label" style={{margin:0}}>Sampling Temperature</label>
                <span>{temperature}</span>
              </div>
              <input 
                type="range" 
                min="0.1" 
                max="1.0" 
                step="0.05"
                value={temperature}
                onChange={(e) => setTemperature(e.target.value)}
                className="form-range"
              />
            </div>

            <div className="form-group">
              <div className="slider-group">
                <label className="form-label" style={{margin:0}}>Max Generation Tokens</label>
                <span>{maxLength}</span>
              </div>
              <input 
                type="range" 
                min="64" 
                max="512" 
                step="32"
                value={maxLength}
                onChange={(e) => setMaxLength(e.target.value)}
                className="form-range"
              />
            </div>

            <button 
              type="submit" 
              className="btn-primary"
              disabled={loading || !topic.trim()}
            >
              {loading ? (
                <>
                  <div className="spinner"></div>
                  <span>Generating Knowledge Card...</span>
                </>
              ) : (
                <>
                  <span>✨</span>
                  <span>Generate Knowledge Card</span>
                </>
              )}
            </button>
          </form>

          {/* History Sidebar */}
          {history.length > 0 && (
            <div style={{ marginTop: '2rem' }}>
              <div className="form-label" style={{ marginBottom: '0.75rem' }}>Recent Generations</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                {history.map((h, idx) => (
                  <button
                    key={idx}
                    className="btn-secondary"
                    style={{ justifyContent: 'space-between', width: '100%', fontSize: '0.8rem' }}
                    onClick={() => {
                      setTopic(h.topic);
                      setCardType(h.type);
                      setGeneratedCard(h);
                    }}
                  >
                    <span>{h.topic}</span>
                    <span style={{ opacity: 0.6, fontSize: '0.7rem' }}>{h.type}</span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Card Display Panel */}
        <div className="glass-panel">
          {error && (
            <div style={{ padding: '1rem', background: 'rgba(239, 68, 68, 0.15)', border: '1px solid rgba(239, 68, 68, 0.4)', borderRadius: '12px', color: '#fca5a5', marginBottom: '1.5rem' }}>
              <strong>Error:</strong> {error}
              {!isOnline && (
                <div style={{ marginTop: '0.5rem', fontSize: '0.85rem' }}>
                  Make sure the FastAPI server is running with <code>uvicorn api.main:app --reload</code>.
                </div>
              )}
            </div>
          )}

          {loading ? (
            <div className="empty-state">
              <div className="spinner" style={{ width: '40px', height: '40px' }}></div>
              <div style={{ fontSize: '1.2rem', fontWeight: 600, color: '#f8fafc' }}>
                Synthesizing {topic} Card...
              </div>
              <p style={{ maxWidth: '400px', fontSize: '0.9rem' }}>
                Extracting domain concepts, synthesizing production-ready code examples and best practices.
              </p>
            </div>
          ) : generatedCard ? (
            <div className="card-display">
              <div className="card-header-bar">
                <div>
                  <h2 className="card-title-lg">{generatedCard.title}</h2>
                  <div className="card-meta">
                    <span className="card-badge">{generatedCard.type ? generatedCard.type.replace('_', ' ') : 'Concept'}</span>
                    <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                      Topic: <strong>{generatedCard.topic}</strong>
                    </span>
                  </div>
                </div>
                <div className="card-actions">
                  <button className="btn-secondary" onClick={() => copyToClipboard(generatedCard.content)}>
                    <span>📋</span> Copy
                  </button>
                  <button className="btn-secondary" onClick={downloadMarkdown}>
                    <span>⬇️</span> Markdown
                  </button>
                </div>
              </div>

              <div className="card-body-content">
                {generatedCard.detected_domains && Object.keys(generatedCard.detected_domains).length > 0 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', marginBottom: '1rem' }}>
                    {Object.entries(generatedCard.detected_domains).map(([dId, weight]) => (
                      <span key={dId} className="card-badge" style={{ background: 'rgba(56, 189, 248, 0.15)', color: '#38bdf8', border: '1px solid rgba(56, 189, 248, 0.3)' }}>
                        {dId.toUpperCase()} {Math.round(weight * 100)}%
                      </span>
                    ))}
                  </div>
                )}
                <MarkdownRenderer content={generatedCard.content} />
                {generatedCard.sources && generatedCard.sources.length > 0 && (
                  <div style={{ marginTop: '1.5rem', paddingTop: '1rem', borderTop: '1px solid var(--border-subtle)' }}>
                    <div style={{ fontSize: '0.85rem', fontWeight: 700, color: '#94a3b8', marginBottom: '0.6rem' }}>
                      🔎 Grounded RAG Citations ({generatedCard.sources.length})
                    </div>
                    <div style={{ display: 'grid', gap: '0.5rem' }}>
                      {generatedCard.sources.map((src, idx) => (
                        <div key={idx} style={{ padding: '0.65rem 0.85rem', background: 'rgba(255,255,255,0.03)', borderRadius: '8px', border: '1px solid var(--border-subtle)', fontSize: '0.8rem' }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.2rem' }}>
                            <strong style={{ color: '#e2e8f0' }}>{src.title}</strong>
                            <span style={{ color: '#38bdf8' }}>{src.domain_id} · score {src.score}</span>
                          </div>
                          <div style={{ color: 'var(--text-secondary)' }}>{src.snippet}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="empty-state">
              <div className="empty-icon">🎴</div>
              <div style={{ fontSize: '1.25rem', fontWeight: 600, color: '#f8fafc' }}>
                No Card Generated Yet
              </div>
              <p style={{ maxWidth: '450px', fontSize: '0.9rem' }}>
                Select a topic on the left or enter any web development subject (HTML, CSS, React, TypeScript, APIs) and click <strong>Generate Knowledge Card</strong>.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ==========================================
// 2. Topic Explorer View
// ==========================================
function TopicExplorerView({ onSelectTopic, activeDomain = 'webdev', activeDomainObj }) {
  const [topicsData, setTopicsData] = useState(null);
  const [search, setSearch] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    fetch(`${API_BASE}/topics?domain=${encodeURIComponent(activeDomain)}`)
      .then(res => res.json())
      .then(data => {
        setTopicsData(data);
        setLoading(false);
      })
      .catch(() => {
        // Fallback default topics if API offline
        setTopicsData({
          "Frontend": [
            { name: "HTML", description: "Semantic markup, accessibility, and modern DOM elements." },
            { name: "CSS", description: "Responsive layouts with Flexbox, CSS Grid, and custom variables." },
            { name: "JavaScript", description: "Asynchronous workflows, Event Loop, closures, and ES6+ features." },
            { name: "React", description: "Component-driven UI, state management, and modern React Hooks." },
            { name: "Vue", description: "Progressive JavaScript framework with reactive Composition API." },
            { name: "TypeScript", description: "Static typing, generics, interfaces, and union types." }
          ],
          "Backend": [
            { name: "Node.js", description: "V8-powered asynchronous JavaScript runtime for server applications." },
            { name: "Express", description: "Minimalist, robust REST API routing and middleware pipelines." },
            { name: "FastAPI", description: "Modern, high-performance Python web framework with Pydantic typing." },
            { name: "Django", description: "Batteries-included full-stack Python web framework with built-in ORM." }
          ]
        });
        setLoading(false);
      });
  }, [activeDomain]);

  if (loading) {
    return (
      <div className="empty-state">
        <div className="spinner"></div>
        <div>Loading topic directory...</div>
      </div>
    );
  }

  return (
    <div>
      <div className="hero">
        <h1 className="hero-title">Interactive Topic Directory</h1>
        <p className="hero-subtitle">
          Explore curated full-stack web development categories. Click on any topic to immediately synthesize knowledge cards.
        </p>
      </div>

      <div style={{ maxWidth: '600px', margin: '0 auto 2.5rem auto' }}>
        <input 
          type="text" 
          className="form-input" 
          placeholder="🔍 Search topics (e.g. React, SQL, Docker, FastAPI)..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>

      <div className="topic-categories">
        {Object.entries(topicsData || {}).map(([category, topics]) => {
          const filteredTopics = topics.filter(t => 
            t.name.toLowerCase().includes(search.toLowerCase()) || 
            (t.description && t.description.toLowerCase().includes(search.toLowerCase()))
          );

          if (filteredTopics.length === 0) return null;

          return (
            <div key={category}>
              <h2 className="category-title">
                <span>{category === 'Frontend' ? '🎨' : category === 'Backend' ? '⚙️' : category === 'Database' ? '🗄️' : '🚀'}</span>
                {category}
              </h2>
              <div className="topics-grid">
                {filteredTopics.map((t) => (
                  <div 
                    key={t.name} 
                    className="topic-card"
                    onClick={() => onSelectTopic(t.name)}
                  >
                    <div>
                      <div className="topic-card-header">
                        <span className="topic-card-name">{t.name}</span>
                        <span className="card-badge" style={{ fontSize: '0.65rem' }}>{category}</span>
                      </div>
                      <p className="topic-card-desc">{t.description}</p>
                    </div>
                    <div className="topic-card-footer">
                      <span>Generate Card</span>
                      <span>→</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ==========================================
// 3. AI Playground View (Streaming + RAG + Neural)
// ==========================================
function PlaygroundView({ isOnline, activeDomain = 'auto' }) {
  const [prompt, setPrompt] = useState('How do I build a HIPAA-compliant patient REST API secured against SQL injection and JWT attacks?');
  const [maxLength, setMaxLength] = useState(384);
  const [temperature, setTemperature] = useState(0.7);
  const [mode, setMode] = useState('hybrid');
  const [useStreaming, setUseStreaming] = useState(true);
  const [useSpeculative, setUseSpeculative] = useState(false);
  const [quantizeKv, setQuantizeKv] = useState(false);
  const [loading, setLoading] = useState(false);
  const [generatedText, setGeneratedText] = useState('');
  const [routeMeta, setRouteMeta] = useState(null);
  const [inferenceStats, setInferenceStats] = useState(null);
  const [toolResults, setToolResults] = useState([]);
  const [citations, setCitations] = useState([]);
  const [sessionId, setSessionId] = useState(() => `chat-${Date.now().toString(36)}`);
  const [turnsCount, setTurnsCount] = useState(0);
  const [historySummary, setHistorySummary] = useState('');
  const [highlightedSourceIdx, setHighlightedSourceIdx] = useState(null);
  const [guardrailsInfo, setGuardrailsInfo] = useState(null);
  const [error, setError] = useState(null);

  const presets = [
    { label: "Cross-Domain HIPAA API", text: "How do I build a HIPAA-compliant patient REST API secured against SQL injection and JWT attacks?" },
    { label: "Medical eGFR & DKA", text: "Calculate eGFR for a 58 year old female with creatinine 1.4 and check interaction between warfarin and aspirin." },
    { label: "Finance WACC & VaR", text: "Calculate WACC with equity 600 debt 400 cost of equity 10% cost of debt 5% tax 20% and 95% VaR for portfolio $100000 volatility 2%." },
    { label: "React Code", text: "Complete this React hook:\n\nfunction useLocalStorage(key, initialValue) {" }
  ];

  const handleResetSession = async () => {
    try {
      await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}`, { method: 'DELETE' });
    } catch {}
    setSessionId(`chat-${Date.now().toString(36)}`);
    setTurnsCount(0);
    setHistorySummary('');
    setGeneratedText('');
    setCitations([]);
    setHighlightedSourceIdx(null);
    setGuardrailsInfo(null);
  };

  const handleGenerateText = async () => {
    if (!prompt.trim()) return;
    setLoading(true);
    setError(null);
    setGeneratedText('');
    setRouteMeta(null);
    setInferenceStats(null);
    setToolResults([]);
    setCitations([]);
    setHighlightedSourceIdx(null);
    setGuardrailsInfo(null);

    try {
      if (useStreaming) {
        const response = await fetch(`${API_BASE}/generate-stream`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: prompt.trim(),
            domain_id: activeDomain,
            mode,
            max_length: parseInt(maxLength),
            temperature: parseFloat(temperature),
            top_k: 50,
            top_p: 0.95,
            quantize_kv: quantizeKv,
            use_speculative: useSpeculative,
            speculative_gamma: 4,
            session_id: sessionId,
            include_citations: true,
          }),
        });

        if (!response.ok) {
          throw new Error(`Stream error: ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split('\n\n');
          buffer = parts.pop() || '';
          for (const part of parts) {
            if (!part.startsWith('data: ')) continue;
            const payload = JSON.parse(part.slice(6));
            if (payload.type === 'meta') {
              setRouteMeta(payload);
              if (payload.turns_count !== undefined && payload.turns_count !== null) setTurnsCount(payload.turns_count);
              if (payload.history_summary) setHistorySummary(payload.history_summary);
            } else if (payload.type === 'token') {
              setGeneratedText(prev => prev + payload.content);
            } else if (payload.type === 'stats') {
              setInferenceStats(payload.stats);
            } else if (payload.type === 'tools') {
              setToolResults(payload.tool_results || []);
            } else if (payload.type === 'guardrails') {
              setGuardrailsInfo(payload.guardrails || null);
            } else if (payload.type === 'citations') {
              setCitations(payload.citations || []);
            } else if (payload.type === 'session') {
              if (payload.turns_count !== undefined) setTurnsCount(payload.turns_count);
              if (payload.history_summary) setHistorySummary(payload.history_summary);
            }
          }
        }
      } else {
        const response = await fetch(`${API_BASE}/generate-text`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: prompt.trim(),
            domain_id: activeDomain,
            mode,
            max_length: parseInt(maxLength),
            temperature: parseFloat(temperature),
            top_k: 50,
            top_p: 0.95,
            quantize_kv: quantizeKv,
            use_speculative: useSpeculative,
            speculative_gamma: 4,
            session_id: sessionId,
            include_citations: true,
          }),
        });

        if (!response.ok) {
          const err = await response.json().catch(() => ({}));
          throw new Error(err.detail || `Server error: ${response.status}`);
        }

        const data = await response.json();
        setGeneratedText(data.generated_text);
        setRouteMeta({
          domain_id: data.domain_id,
          detected_domains: data.detected_domains,
          sources: data.sources,
        });
        if (data.stats) setInferenceStats(data.stats);
        if (data.tool_results) setToolResults(data.tool_results);
        if (data.citations) setCitations(data.citations);
        if (data.guardrails) setGuardrailsInfo(data.guardrails);
        if (data.turns_count !== undefined && data.turns_count !== null) setTurnsCount(data.turns_count);
        if (data.history_summary) setHistorySummary(data.history_summary);
      }
    } catch (err) {
      setError(err.message || "Failed to generate text.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="hero">
        <h1 className="hero-title">Multi-Domain AI Playground</h1>
        <p className="hero-subtitle">
          Test semantic domain routing, Hybrid RAG grounding, real-time SSE streaming, or direct neural transformer sampling.
        </p>
      </div>

      <div className="generator-layout">
        {/* Input Panel */}
        <div className="glass-panel">
          <h2 className="panel-title"><span>✍️</span> Prompt Studio</h2>
          
          <div className="form-group">
            <label className="form-label">Presets</label>
            <div className="topic-pills">
              {presets.map((p, idx) => (
                <button 
                  key={idx} 
                  className="topic-pill"
                  onClick={() => setPrompt(p.text)}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          <div className="form-group">
            <label className="form-label">Inference Mode</label>
            <select className="form-select" value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="hybrid">Hybrid (Auto-Route + RAG Grounded)</option>
              <option value="neural">Direct Neural Transformer (KV Cache + LoRA/DoRA)</option>
            </select>
          </div>

          <div className="form-group" style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', cursor: 'pointer', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
              <input type="checkbox" checked={useStreaming} onChange={(e) => setUseStreaming(e.target.checked)} />
              Enable Real-Time SSE Token Streaming
            </label>
            <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', cursor: 'pointer', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
              <input type="checkbox" checked={useSpeculative} onChange={(e) => setUseSpeculative(e.target.checked)} disabled={mode !== 'neural'} />
              Speculative Decoding (Draft-Verify, Neural Mode)
            </label>
            <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', cursor: 'pointer', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
              <input type="checkbox" checked={quantizeKv} onChange={(e) => setQuantizeKv(e.target.checked)} disabled={mode !== 'neural'} />
              INT8 KV-Cache Compression (Neural Mode)
            </label>
          </div>

          <div className="form-group">
            <label className="form-label">Prompt / Code Snippet</label>
            <textarea 
              className="form-textarea" 
              rows="7"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Enter any cross-domain question or code..."
            />
          </div>

          <div className="form-group">
            <div className="slider-group">
              <label className="form-label" style={{margin:0}}>Sampling Temperature</label>
              <span>{temperature}</span>
            </div>
            <input 
              type="range" 
              min="0.1" 
              max="1.0" 
              step="0.05"
              value={temperature}
              onChange={(e) => setTemperature(e.target.value)}
              className="form-range"
            />
          </div>

          <div className="form-group">
            <div className="slider-group">
              <label className="form-label" style={{margin:0}}>Max Output Tokens</label>
              <span>{maxLength}</span>
            </div>
            <input 
              type="range" 
              min="32" 
              max="512" 
              step="32"
              value={maxLength}
              onChange={(e) => setMaxLength(e.target.value)}
              className="form-range"
            />
          </div>

          <div className="form-group" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
            <span className="card-badge" style={{ background: 'rgba(16, 185, 129, 0.14)', color: '#6ee7b7', border: '1px solid rgba(16, 185, 129, 0.35)' }}>
              💬 Multi-Turn Memory ({turnsCount} turns)
            </span>
            <button type="button" className="btn-secondary" style={{ padding: '0.25rem 0.65rem', fontSize: '0.75rem' }} onClick={handleResetSession}>
              New Session
            </button>
          </div>
          {historySummary && (
            <div style={{ padding: '0.6rem 0.75rem', marginBottom: '0.75rem', borderRadius: '8px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)', fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
              <strong>Context Summary:</strong> {historySummary}
            </div>
          )}

          <button 
            className="btn-primary"
            onClick={handleGenerateText}
            disabled={loading || !prompt.trim()}
          >
            {loading ? <div className="spinner"></div> : <span>⚡ Run Inference</span>}
          </button>
        </div>

        {/* Output Panel */}
        <div className="glass-panel">
          <h2 className="panel-title"><span>💬</span> Output Response</h2>
          
          {error && (
            <div style={{ padding: '1rem', background: 'rgba(239, 68, 68, 0.15)', border: '1px solid rgba(239, 68, 68, 0.4)', borderRadius: '12px', color: '#fca5a5', marginBottom: '1.5rem' }}>
              <strong>Error:</strong> {error}
            </div>
          )}

          {routeMeta && routeMeta.detected_domains && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', marginBottom: '1rem' }}>
              {Object.entries(routeMeta.detected_domains).map(([dId, weight]) => (
                <span key={dId} className="card-badge" style={{ background: 'rgba(168, 85, 247, 0.18)', color: '#c084fc', border: '1px solid rgba(168, 85, 247, 0.35)' }}>
                  Routed: {dId.toUpperCase()} ({Math.round(weight * 100)}%)
                </span>
              ))}
              {inferenceStats && inferenceStats.acceptance_rate !== undefined && (
                <span className="card-badge" style={{ background: 'rgba(16, 185, 129, 0.18)', color: '#6ee7b7', border: '1px solid rgba(16, 185, 129, 0.35)' }}>
                  ⚡ Speculative: {Math.round(inferenceStats.acceptance_rate * 100)}% accept · {inferenceStats.tokens_per_sec} tok/s
                </span>
              )}
              {inferenceStats && inferenceStats.quantized_kv && (
                <span className="card-badge" style={{ background: 'rgba(56, 189, 248, 0.18)', color: '#38bdf8', border: '1px solid rgba(56, 189, 248, 0.35)' }}>
                  🗜️ INT8 KV Cache ({inferenceStats.kv_cache_bytes || 0} B)
                </span>
              )}
              {inferenceStats && inferenceStats.moe_expert_usage && Object.entries(inferenceStats.moe_expert_usage).map(([dId, layers]) => {
                const firstLayer = Object.values(layers)[0] || [];
                const summary = firstLayer.map((v, i) => `E${i}:${Math.round(v * 100)}%`).join(' ');
                return (
                  <span key={`moe-${dId}`} className="card-badge" style={{ background: 'rgba(244, 114, 182, 0.18)', color: '#f472b6', border: '1px solid rgba(244, 114, 182, 0.35)' }}>
                    🧠 MoE-LoRA [{dId.toUpperCase()}] {summary}
                  </span>
                );
              })}
              {toolResults && toolResults.map((t, i) => (
                <span key={`tool-${i}`} className="card-badge" style={{
                  background: t.status === 'verified' ? 'rgba(16, 185, 129, 0.16)' : 'rgba(245, 158, 11, 0.18)',
                  color: t.status === 'verified' ? '#6ee7b7' : '#fbbf24',
                  border: t.status === 'verified' ? '1px solid rgba(16, 185, 129, 0.35)' : '1px solid rgba(245, 158, 11, 0.4)'
                }}>
                  🛠️ {t.tool}: {t.summary}
                </span>
              ))}
              {guardrailsInfo && guardrailsInfo.pii_redaction?.redacted_count > 0 && (
                <span className="card-badge" style={{ background: 'rgba(245, 158, 11, 0.18)', color: '#fbbf24', border: '1px solid rgba(245, 158, 11, 0.4)' }}>
                  🔒 Scrubbed {guardrailsInfo.pii_redaction.redacted_count} PII/PHI item(s)
                </span>
              )}
              {guardrailsInfo && guardrailsInfo.confidence_gate?.gated_domain && (
                <span className="card-badge" style={{
                  background: guardrailsInfo.confidence_gate.passed ? 'rgba(16, 185, 129, 0.16)' : 'rgba(239, 68, 68, 0.18)',
                  color: guardrailsInfo.confidence_gate.passed ? '#6ee7b7' : '#fca5a5',
                  border: guardrailsInfo.confidence_gate.passed ? '1px solid rgba(16, 185, 129, 0.35)' : '1px solid rgba(239, 68, 68, 0.45)'
                }}>
                  🛡️ Confidence Gate [{guardrailsInfo.confidence_gate.domain_id.toUpperCase()}]: {guardrailsInfo.confidence_gate.max_rrf_score} / {guardrailsInfo.confidence_gate.threshold} ({guardrailsInfo.confidence_gate.passed ? 'PASS' : guardrailsInfo.confidence_gate.action.toUpperCase()})
                </span>
              )}
            </div>
          )}

          {loading && !generatedText ? (
            <div className="empty-state">
              <div className="spinner" style={{ width: '40px', height: '40px' }}></div>
              <div>Routing domain context & streaming response...</div>
            </div>
          ) : generatedText ? (
            <div className="code-block" style={{ margin: 0, minHeight: '300px' }}>
              <div className="code-header">
                <span>Model Output ({mode.toUpperCase()})</span>
                <button 
                  className="btn-secondary" 
                  style={{ padding: '0.2rem 0.6rem', fontSize: '0.75rem' }}
                  onClick={() => {
                    navigator.clipboard.writeText(generatedText);
                    alert("Copied to clipboard!");
                  }}
                >
                  Copy Text
                </button>
              </div>
              <div style={{ padding: '1.25rem' }}>
                <MarkdownRenderer content={generatedText} onCitationClick={(idx) => setHighlightedSourceIdx(idx)} />
              </div>
              {routeMeta && routeMeta.sources && routeMeta.sources.length > 0 && (
                <div style={{ padding: '1rem 1.25rem', borderTop: '1px solid var(--border-subtle)', background: 'rgba(15, 23, 42, 0.55)' }}>
                  <div style={{ fontSize: '0.8rem', fontWeight: 600, color: '#38bdf8', marginBottom: '0.6rem' }}>
                    📚 Claim Citations & Grounded Source Chunks ({citations.length} links)
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                    {routeMeta.sources.map((src, sIdx) => {
                      const num = src.index || sIdx + 1;
                      const isActive = highlightedSourceIdx === num;
                      return (
                        <div key={num} style={{
                          padding: '0.65rem 0.85rem',
                          borderRadius: '8px',
                          background: isActive ? 'rgba(56, 189, 248, 0.14)' : 'rgba(255,255,255,0.03)',
                          border: isActive ? '1px solid rgba(56, 189, 248, 0.65)' : '1px solid var(--border-subtle)',
                          fontSize: '0.8rem',
                        }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.25rem' }}>
                            <strong>[{num}] {src.title}</strong>
                            <span className="card-badge" style={{ fontSize: '0.7rem' }}>{src.domain_id} · {src.source}</span>
                          </div>
                          <div style={{ color: 'var(--text-secondary)', fontSize: '0.78rem' }}>{src.snippet}</div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="empty-state">
              <div className="empty-icon">💻</div>
              <div>Ready for inference</div>
              <p style={{ fontSize: '0.875rem' }}>Click <strong>Run Inference</strong> to test multi-domain generation.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ==========================================
// 4. Domain, Knowledge & Training Studio View
// ==========================================
function DomainStudioView({ domains, onRefreshDomains, onSelectDomain }) {
  const [domainId, setDomainId] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [icon, setIcon] = useState('🧬');
  const [description, setDescription] = useState('');
  const [topicsText, setTopicsText] = useState('');

  const [kbDomain, setKbDomain] = useState('medical');
  const [kbTitle, setKbTitle] = useState('');
  const [kbContent, setKbContent] = useState('');
  const [kbTags, setKbTags] = useState('');
  const [uploadFile, setUploadFile] = useState(null);
  const [ingestUrl, setIngestUrl] = useState('');

  const [trainDomain, setTrainDomain] = useState('medical');
  const [trainMode, setTrainMode] = useState('dora');
  const [trainEpochs, setTrainEpochs] = useState(2);
  const [trainRank, setTrainRank] = useState(16);
  const [replayRatio, setReplayRatio] = useState(0.18);
  const [fuseMethod, setFuseMethod] = useState('dare_ties');
  const [fuseDensity, setFuseDensity] = useState(0.5);
  const [fuseDropRate, setFuseDropRate] = useState(0.2);
  const [jobStatus, setJobStatus] = useState(null);
  const [statusMsg, setStatusMsg] = useState('');

  useEffect(() => {
    if (!trainDomain) return;
    const poll = async () => {
      try {
        const res = await fetch(`${API_BASE}/domains/${encodeURIComponent(trainDomain)}/train-status`);
        if (res.ok) {
          const data = await res.json();
          setJobStatus(data);
        }
      } catch {}
    };
    poll();
    const timer = setInterval(poll, 2000);
    return () => clearInterval(timer);
  }, [trainDomain]);

  const handleCreateDomain = async (e) => {
    e.preventDefault();
    if (!domainId.trim() || !displayName.trim()) return;
    setStatusMsg('');
    try {
      const res = await fetch(`${API_BASE}/domains/create`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          domain_id: domainId.trim(),
          display_name: displayName.trim(),
          icon: icon.trim() || '✨',
          description: description.trim(),
          default_topics: topicsText.split(',').map(s => s.trim()).filter(Boolean),
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      setStatusMsg(`Created domain "${displayName}"! Now selectable in the header.`);
      setDomainId('');
      setDisplayName('');
      setDescription('');
      setTopicsText('');
      if (onRefreshDomains) await onRefreshDomains();
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
  };

  const handleAddKnowledge = async (e) => {
    e.preventDefault();
    if (!kbTitle.trim() || !kbContent.trim()) return;
    setStatusMsg('');
    try {
      const res = await fetch(`${API_BASE}/domains/${encodeURIComponent(kbDomain)}/knowledge`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: kbTitle.trim(),
          content: kbContent.trim(),
          tags: kbTags.split(',').map(s => s.trim()).filter(Boolean),
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      setStatusMsg(`Indexed "${kbTitle}" into [${kbDomain}] Hybrid RRF RAG repository!`);
      setKbTitle('');
      setKbContent('');
      setKbTags('');
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
  };

  const handleFileUpload = async () => {
    if (!uploadFile) return;
    setStatusMsg('');
    try {
      const formData = new FormData();
      formData.append('file', uploadFile);
      const res = await fetch(`${API_BASE}/domains/${encodeURIComponent(kbDomain)}/upload`, {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Upload failed');
      setStatusMsg(`Uploaded "${data.filename}" (${data.chunks_indexed} chunks indexed into [${kbDomain}] RAG)!`);
      setUploadFile(null);
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
  };

  const handleIngestUrl = async () => {
    if (!ingestUrl.trim()) return;
    setStatusMsg('');
    try {
      const res = await fetch(`${API_BASE}/domains/${encodeURIComponent(kbDomain)}/ingest-url`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: ingestUrl.trim() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'URL ingestion failed');
      setStatusMsg(`Ingested URL "${data.title}" (${data.chunks_indexed} chunks indexed into [${kbDomain}] vector.index)!`);
      setIngestUrl('');
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
  };

  const handleDistill = async () => {
    setStatusMsg('');
    try {
      const res = await fetch(`${API_BASE}/domains/${encodeURIComponent(trainDomain)}/distill`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Distillation failed');
      const r = data.report;
      setStatusMsg(`Distilled [${trainDomain}]: ${r.total_sft} SFT, ${r.total_dpo} DPO, and ${r.eval_cases} Eval cases ready!`);
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
  };

  const handleStartTraining = async () => {
    setStatusMsg('');
    try {
      const res = await fetch(`${API_BASE}/domains/${encodeURIComponent(trainDomain)}/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode: trainMode,
          epochs: parseInt(trainEpochs),
          batch_size: 2,
          rank: parseInt(trainRank),
          replay_ratio: parseFloat(replayRatio),
          incremental: true,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Training launch failed');
      setJobStatus(data);
      setStatusMsg(`Started ${trainMode.toUpperCase()} continual job (${Math.round(replayRatio * 100)}% replay) for [${trainDomain}]!`);
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
  };

  const handleFuseAdapters = async () => {
    setStatusMsg('');
    try {
      const candidates = domains.filter(d => d.has_adapter && d.adapter_mode !== 'moe_lora').slice(0, 2);
      const weights = {};
      if (candidates.length > 0) {
        candidates.forEach(d => { weights[d.id] = 1.0; });
      } else {
        weights[trainDomain] = 1.0;
      }
      const res = await fetch(`${API_BASE}/domains/fuse`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          domain_weights: weights,
          method: fuseMethod,
          density: parseFloat(fuseDensity),
          drop_rate: parseFloat(fuseDropRate),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Adapter fusion failed');
      const f = data.fusion;
      setStatusMsg(`Fused [${Object.keys(f.source_domains).join(' + ')}] via ${f.method.toUpperCase()} into active adapter "${f.target_adapter_id}"!`);
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`);
    }
  };

  return (
    <div>
      <div className="hero">
        <h1 className="hero-title">Domain, Knowledge & Training Studio</h1>
        <p className="hero-subtitle">
          Register new AI fields, upload documents into Hybrid RRF RAG, auto-distill SFT/DPO datasets, and train DoRA/MoE-LoRA/DPO adapters in-browser.
        </p>
      </div>

      {statusMsg && (
        <div style={{ padding: '1rem', marginBottom: '1.5rem', background: 'rgba(16, 185, 129, 0.15)', border: '1px solid rgba(16, 185, 129, 0.4)', borderRadius: '12px', color: '#6ee7b7' }}>
          {statusMsg}
        </div>
      )}

      <div className="generator-layout" style={{ marginBottom: '2rem' }}>
        <div className="glass-panel">
          <h2 className="panel-title"><span>✨</span> Register New Domain</h2>
          <form onSubmit={handleCreateDomain}>
            <div className="form-group">
              <label className="form-label">Domain ID (lowercase)</label>
              <input className="form-input" placeholder="e.g. agriculture, biotech, realestate" value={domainId} onChange={e => setDomainId(e.target.value)} required />
            </div>
            <div className="form-group">
              <label className="form-label">Display Name</label>
              <input className="form-input" placeholder="e.g. Precision Agriculture AI" value={displayName} onChange={e => setDisplayName(e.target.value)} required />
            </div>
            <div className="form-group">
              <label className="form-label">Emoji Icon</label>
              <input className="form-input" placeholder="🌾" value={icon} onChange={e => setIcon(e.target.value)} />
            </div>
            <div className="form-group">
              <label className="form-label">Description</label>
              <input className="form-input" placeholder="Crop yield modeling, soil health, pest triage..." value={description} onChange={e => setDescription(e.target.value)} />
            </div>
            <div className="form-group">
              <label className="form-label">Default Topics (comma separated)</label>
              <input className="form-input" placeholder="Soil Nitrogen Cycling, Drip Irrigation, Crop Rotation" value={topicsText} onChange={e => setTopicsText(e.target.value)} />
            </div>
            <button type="submit" className="btn-primary">Create Field Domain</button>
          </form>
        </div>

        <div className="glass-panel">
          <h2 className="panel-title"><span>📥</span> Ingest Knowledge & Files (RRF RAG)</h2>
          <div className="form-group">
            <label className="form-label">Target Domain</label>
            <select className="form-select" value={kbDomain} onChange={e => setKbDomain(e.target.value)}>
              {domains.map(d => (
                <option key={d.id} value={d.id}>{d.icon} {d.name}</option>
              ))}
            </select>
          </div>
          <div className="form-group" style={{ padding: '0.85rem', borderRadius: '10px', background: 'rgba(255,255,255,0.03)', border: '1px dashed rgba(56,189,248,0.4)' }}>
            <label className="form-label">Upload File (.txt, .md, .docx, .pdf, .json, .jsonl)</label>
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', flexWrap: 'wrap', marginBottom: '0.65rem' }}>
              <input type="file" accept=".txt,.md,.docx,.json,.jsonl,.pdf,.html" onChange={e => setUploadFile(e.target.files?.[0] || null)} style={{ fontSize: '0.8rem', color: '#cbd5e1' }} />
              <button type="button" className="btn-secondary" onClick={handleFileUpload} disabled={!uploadFile}>Upload & Chunk</button>
            </div>
            <label className="form-label">Or Ingest Web Page URL (Prose & Tables)</label>
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
              <input className="form-input" style={{ margin: 0 }} placeholder="https://example.com/guidelines" value={ingestUrl} onChange={e => setIngestUrl(e.target.value)} />
              <button type="button" className="btn-secondary" style={{ whiteSpace: 'nowrap' }} onClick={handleIngestUrl} disabled={!ingestUrl.trim()}>Ingest URL</button>
            </div>
          </div>
          <form onSubmit={handleAddKnowledge}>
            <div className="form-group">
              <label className="form-label">Document / Protocol Title</label>
              <input className="form-input" placeholder="e.g. Updated Clinical Triage Rule" value={kbTitle} onChange={e => setKbTitle(e.target.value)} required />
            </div>
            <div className="form-group">
              <label className="form-label">Knowledge Content</label>
              <textarea className="form-textarea" rows="4" placeholder="Paste domain guidelines, procedures, statutes, or facts..." value={kbContent} onChange={e => setKbContent(e.target.value)} required />
            </div>
            <div className="form-group">
              <label className="form-label">Search Tags (comma separated)</label>
              <input className="form-input" placeholder="protocol, guidelines, 2026" value={kbTags} onChange={e => setKbTags(e.target.value)} />
            </div>
            <button type="submit" className="btn-primary">Index into RAG Store</button>
          </form>
        </div>
      </div>

      {/* In-Browser Training Job Runner */}
      <div className="glass-panel">
        <h2 className="panel-title"><span>🚀</span> In-Browser Adapter Training & Alignment Runner</h2>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: '1rem', marginBottom: '1.25rem' }}>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Target Domain</label>
            <select className="form-select" value={trainDomain} onChange={e => setTrainDomain(e.target.value)}>
              {domains.map(d => (
                <option key={d.id} value={d.id}>{d.icon} {d.name}</option>
              ))}
            </select>
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Adaptation / Alignment Mode</label>
            <select className="form-select" value={trainMode} onChange={e => setTrainMode(e.target.value)}>
              <option value="dora">DoRA (Weight-Decomposed LoRA)</option>
              <option value="lora">Standard LoRA</option>
              <option value="moe_lora">Token-Level MoE-LoRA (4 Experts)</option>
              <option value="dpo">DPO Preference Alignment</option>
              <option value="grpo">GRPO Reasoning Alignment</option>
            </select>
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Epochs ({trainEpochs})</label>
            <input type="range" min="1" max="10" value={trainEpochs} onChange={e => setTrainEpochs(e.target.value)} className="form-range" />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Adapter Rank ({trainRank})</label>
            <input type="range" min="4" max="32" step="4" value={trainRank} onChange={e => setTrainRank(e.target.value)} className="form-range" />
          </div>
          <div className="form-group" style={{ margin: 0 }}>
            <label className="form-label">Continual Replay Mix ({Math.round(replayRatio * 100)}%)</label>
            <input type="range" min="0" max="0.35" step="0.02" value={replayRatio} onChange={e => setReplayRatio(e.target.value)} className="form-range" />
          </div>
        </div>

        <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', alignItems: 'center', marginBottom: '1rem' }}>
          <button type="button" className="btn-secondary" onClick={handleDistill}>
            <span>🧪</span> 1. Auto-Distill SFT & DPO Data
          </button>
          <button type="button" className="btn-primary" style={{ width: 'auto', padding: '0.7rem 1.5rem' }} onClick={handleStartTraining} disabled={jobStatus?.status === 'running'}>
            {jobStatus?.status === 'running' ? 'Training Running...' : `⚡ 2. Start ${trainMode.toUpperCase()} Training`}
          </button>
          <select className="form-select" style={{ width: '165px' }} value={fuseMethod} onChange={e => setFuseMethod(e.target.value)}>
            <option value="dare_ties">DARE + TIES</option>
            <option value="ties">TIES-Merging</option>
            <option value="dare">DARE Drop/Rescale</option>
            <option value="linear">Linear Blend</option>
          </select>
          <button type="button" className="btn-secondary" onClick={handleFuseAdapters}>
            <span>🧬</span> Fuse Adapters ({Math.round(fuseDensity * 100)}% density)
          </button>
        </div>

        {jobStatus && jobStatus.status !== 'idle' && (
          <div style={{ padding: '1rem', borderRadius: '12px', background: 'rgba(15, 23, 42, 0.7)', border: '1px solid var(--border-subtle)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.5rem', fontSize: '0.9rem' }}>
              <span>Job Status: <strong style={{ color: jobStatus.status === 'completed' ? '#10b981' : (jobStatus.status === 'failed' ? '#ef4444' : '#38bdf8') }}>{jobStatus.status.toUpperCase()}</strong> ({jobStatus.mode})</span>
              <span>Epoch {jobStatus.current_epoch || 0} / {jobStatus.epochs || trainEpochs}</span>
            </div>
            {jobStatus.history && jobStatus.history.length > 0 && (
              <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                {jobStatus.history.map((h, i) => (
                  <span key={i} className="card-badge">
                    Ep {h.epoch}: loss {h.train_loss}{h.val_perplexity ? ` · PPL ${h.val_perplexity}` : ''}
                  </span>
                ))}
              </div>
            )}
            {jobStatus.error && <div style={{ color: '#fca5a5', marginTop: '0.5rem', fontSize: '0.85rem' }}>{jobStatus.error}</div>}
          </div>
        )}
      </div>
    </div>
  );
}

// ==========================================
// 5. Model Diagnostics, Benchmark & Edge Export View
// ==========================================
function DiagnosticsView({ backendStatus, modelInfo }) {
  const [metrics, setMetrics] = useState(null);
  const [benchDomain, setBenchDomain] = useState('medical');
  const [benchResult, setBenchResult] = useState(null);
  const [exportResult, setExportResult] = useState(null);

  useEffect(() => {
    fetch(`${API_BASE}/diagnostics/metrics`)
      .then(res => res.ok ? res.json() : null)
      .then(data => setMetrics(data))
      .catch(() => {});
  }, []);

  const handleBenchmark = async () => {
    const res = await fetch(`${API_BASE}/domains/${encodeURIComponent(benchDomain)}/benchmark`, { method: 'POST' });
    if (res.ok) setBenchResult(await res.json());
  };

  const handleExport = async (bits) => {
    const res = await fetch(`${API_BASE}/domains/${encodeURIComponent(benchDomain)}/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ bits }),
    });
    if (res.ok) setExportResult(await res.json());
  };

  return (
    <div>
      <div className="hero">
        <h1 className="hero-title">Model Architecture, Benchmarks & Edge Export</h1>
        <p className="hero-subtitle">
          Technical specifications, GQA + DoRA/MoE adapter metrics, quantitative benchmarks, and INT4/INT8 quantization export.
        </p>
      </div>

      <div className="diag-grid">
        <div className="diag-card">
          <div className="diag-label">Model Architecture</div>
          <div className="diag-value" style={{ fontSize: '1.4rem' }}>GQA + RoPE</div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>
            {metrics?.architecture?.use_sdpa ? 'SDPA FlashAttention Enabled' : 'SwiGLU + RMSNorm'}
          </p>
        </div>

        <div className="diag-card">
          <div className="diag-label">Model Parameters</div>
          <div className="diag-value">
            {modelInfo ? `${(modelInfo.parameters / 1000000).toFixed(2)}M` : '5.72M'}
          </div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>Base Backbone</p>
        </div>

        <div className="diag-card">
          <div className="diag-label">Tokenizer Fidelity</div>
          <div className="diag-value" style={{ color: '#38bdf8' }}>
            {metrics?.tokenizer_fidelity ? `${Math.round(metrics.tokenizer_fidelity.newline_preservation_rate * 100)}%` : '100%'}
          </div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>
            Newline & Indentation Preserved ({modelInfo ? modelInfo.vocab_size : '5000'} vocab)
          </p>
        </div>

        <div className="diag-card">
          <div className="diag-label">Active Domains & RAG</div>
          <div className="diag-value" style={{ fontSize: '1.8rem', color: '#10b981' }}>
            {metrics ? metrics.domains_count : '6'}
          </div>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>
            Device: {backendStatus.device ? backendStatus.device.toUpperCase() : 'CPU'}
          </p>
        </div>
      </div>

      {/* Benchmark & Quantized Edge Export Controls */}
      <div className="glass-panel" style={{ marginBottom: '2rem' }}>
        <h2 className="panel-title"><span>📊</span> Domain Evaluation Benchmark & INT4/INT8 Edge Export</h2>
        <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center', flexWrap: 'wrap', marginBottom: '1rem' }}>
          <select className="form-select" style={{ width: '240px' }} value={benchDomain} onChange={e => setBenchDomain(e.target.value)}>
            {(metrics?.domains || [{ id: 'medical', name: 'Medical' }, { id: 'legal', name: 'Legal' }, { id: 'finance', name: 'Finance' }, { id: 'cybersecurity', name: 'Cybersecurity' }, { id: 'edtech', name: 'EdTech' }, { id: 'webdev', name: 'WebDev' }]).map(d => (
              <option key={d.id} value={d.id}>{d.name}</option>
            ))}
          </select>
          <button className="btn-secondary" onClick={handleBenchmark}>Run Domain Benchmark</button>
          <button className="btn-secondary" onClick={() => handleExport(8)}>Export INT8 + GGUF Bundle</button>
          <button className="btn-secondary" onClick={() => handleExport(4)}>Export INT4 + GGUF Bundle</button>
        </div>
        {benchResult && (
          <div style={{ padding: '1rem', borderRadius: '10px', background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)', marginBottom: '0.75rem', fontSize: '0.85rem' }}>
            <strong>Benchmark [{benchResult.domain_id}]</strong>: Eval Cases: {benchResult.eval_cases} · RAG Recall@3: <strong>{Math.round(benchResult.rag_recall_at_3 * 100)}%</strong> · Distinct-1: {benchResult.distinct_1} · Distinct-2: {benchResult.distinct_2}
            {benchResult.neural_perplexity ? ` · Neural PPL: ${benchResult.neural_perplexity.perplexity}` : ''}
          </div>
        )}
        {exportResult?.manifest && (
          <div style={{ padding: '1rem', borderRadius: '10px', background: 'rgba(16,185,129,0.1)', border: '1px solid rgba(16,185,129,0.35)', fontSize: '0.85rem', color: '#6ee7b7' }}>
            Exported INT{exportResult.manifest.quantization_bits} bundle ({exportResult.manifest.original_mb} MB → <strong>{exportResult.manifest.quantized_mb} MB</strong>, {exportResult.manifest.compression_ratio}x compression) at <code>{exportResult.manifest.bundle_dir}</code>
            {exportResult.manifest.gguf ? ` · GGUF v3: ${exportResult.manifest.gguf.size_mb} MB (${exportResult.manifest.gguf.tensor_count} tensors)` : ''}
          </div>
        )}
      </div>

      {metrics && metrics.multi_tenant_serving && (
        <div className="glass-panel" style={{ marginBottom: '2rem' }}>
          <h2 className="panel-title"><span>⚡</span> Multi-Tenant Adapter Bank & MoE-LoRA Telemetry</h2>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem', marginBottom: '1rem' }}>
            <span className="card-badge" style={{ background: 'rgba(16, 185, 129, 0.18)', color: '#6ee7b7', border: '1px solid rgba(16, 185, 129, 0.35)' }}>
              Punica Context Routing: {metrics.multi_tenant_serving.multi_tenant_enabled ? 'ACTIVE' : 'STANDBY'}
            </span>
            <span className="card-badge" style={{ background: 'rgba(244, 114, 182, 0.18)', color: '#f472b6', border: '1px solid rgba(244, 114, 182, 0.35)' }}>
              MoE-LoRA Hot-Swap: SUPPORTED
            </span>
            {Object.entries(metrics.multi_tenant_serving.loaded_adapters || {}).map(([dId, mode]) => (
              <span key={dId} className="card-badge">
                {dId.toUpperCase()}: {mode.toUpperCase()}
              </span>
            ))}
          </div>
          {metrics.multi_tenant_serving.last_telemetry?.moe_expert_usage ? (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem' }}>
              {Object.entries(metrics.multi_tenant_serving.last_telemetry.moe_expert_usage).map(([dId, layers]) => (
                <div key={dId} style={{ padding: '0.9rem', background: 'rgba(255,255,255,0.03)', borderRadius: '10px', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ fontWeight: 600, marginBottom: '0.5rem', color: '#f472b6' }}>
                    🧠 {dId.toUpperCase()} Expert Routing Load
                  </div>
                  {Object.entries(layers).slice(0, 4).map(([layerName, probs]) => (
                    <div key={layerName} style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginBottom: '0.35rem' }}>
                      <code style={{ color: '#cbd5e1' }}>{layerName}</code>: {probs.map((p, idx) => `E${idx} ${Math.round(p * 100)}%`).join(' · ')}
                    </div>
                  ))}
                </div>
              ))}
            </div>
          ) : (
            <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
              Run a Neural inference query targeting an MoE-LoRA domain (e.g. Cybersecurity) to view live per-expert token routing weights here.
            </p>
          )}
        </div>
      )}

      {metrics && metrics.domains && (
        <div className="glass-panel" style={{ marginBottom: '2rem' }}>
          <h2 className="panel-title"><span>🧩</span> Registered Domain Adapters & RAG Indices</h2>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1rem', marginTop: '1rem' }}>
            {metrics.domains.map(d => (
              <div key={d.id} style={{ padding: '1rem', background: 'rgba(255,255,255,0.03)', borderRadius: '12px', border: '1px solid var(--border-subtle)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                  <strong>{d.icon} {d.name}</strong>
                  <span className="card-badge" style={{ fontSize: '0.7rem' }}>
                    {d.has_adapter ? `${(d.adapter_mode || 'LoRA').toUpperCase()} Ready` : 'RAG Ready'}
                  </span>
                </div>
                <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                  RAG Indexed Docs: <strong>{metrics.rag_indexed_docs?.[d.id] || 0}</strong> · Topics: {d.topics_count}
                  {metrics.vector_indices?.[d.id]?.vector_index_exists ? ` · vec(${metrics.vector_indices[d.id].vector_dim}d/${metrics.vector_indices[d.id].backend})` : ''}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="glass-panel" style={{ marginBottom: '2rem' }}>
        <h2 className="panel-title"><span>🧬</span> Research-Aligned Transformer & PEFT Innovations</h2>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '1.5rem', marginTop: '1rem' }}>
          <div style={{ padding: '1rem', background: 'rgba(255,255,255,0.02)', borderRadius: '12px', border: '1px solid var(--border-subtle)' }}>
            <h3 style={{ color: '#818cf8', marginBottom: '0.4rem' }}>Grouped-Query Attention & SDPA</h3>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              Compresses KV-cache memory via shared key/value heads while dispatching PyTorch Scaled Dot-Product Attention (FlashAttention backend).
            </p>
          </div>

          <div style={{ padding: '1rem', background: 'rgba(255,255,255,0.02)', borderRadius: '12px', border: '1px solid var(--border-subtle)' }}>
            <h3 style={{ color: '#ec4899', marginBottom: '0.4rem' }}>DoRA, MoE-LoRA & DPO/GRPO</h3>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              Supports Weight-Decomposed LoRA (DoRA), token-level MoE-LoRA expert routing, multi-adapter blending, and DPO/GRPO preference alignment.
            </p>
          </div>

          <div style={{ padding: '1rem', background: 'rgba(255,255,255,0.02)', borderRadius: '12px', border: '1px solid var(--border-subtle)' }}>
            <h3 style={{ color: '#06b6d4', marginBottom: '0.4rem' }}>Hybrid RRF RAG & INT4/8 Edge</h3>
            <p style={{ fontSize: '0.875rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
              Fuses BM25 + TF-IDF vector search via Reciprocal Rank Fusion, supports .docx/.md/.jsonl upload, and exports quantized INT4/INT8 bundles.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

// Render React App
ReactDOM.render(<App />, document.getElementById('root'));

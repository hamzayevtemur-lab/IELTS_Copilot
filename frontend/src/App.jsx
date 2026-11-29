import React, { useState, useEffect } from 'react';
import { PromptHeader } from './components/PromptHeader';
import { Editor } from './components/Editor';
import { SuggestionBox } from './components/SuggestionBox';
import { ScoreCard } from './components/ScoreCard';
import { useWordCount } from './hooks/useWordCount';
import { useAutocomplete } from './hooks/useAutocomplete';
import { checkBackendHealth } from './services/api';
import { Sparkles, Timer, RotateCcw, Cpu, CheckCircle2 } from 'lucide-react';

const DEFAULT_QUESTION = "Some people believe that unpaid community service should be a compulsory part of high school programmes. To what extent do you agree or disagree?";

const DEFAULT_DRAFT = "It is argued that high school students should be required to participate in unpaid community work. I completely agree with this view because community service fosters essential social responsibility and provides practical work experience that is invaluable for future careers.\n\nFirstly, engaging in community service instills a sense of civic duty in young individuals. In modern society, many teenagers spend considerable amounts of time focused solely on academic pursuits or electronic entertainment. By contributing to local projects such as helping elderly citizens or cleaning public parks, students learn empathy and understand the diverse challenges within their communities.\n\nSecondly, voluntary work offers hands-on experience that textbooks cannot replicate. Working in non-profit organizations or community centers allows adolescents to develop interpersonal skills, leadership, and teamwork. These competencies enhance their college applications and future job prospects in an increasingly competitive market.\n\nIn conclusion, incorporating mandatory community service into high school curriculums is advantageous for both students and society as a whole.";

export default function App() {
  const [question, setQuestion] = useState(DEFAULT_QUESTION);
  const [draft, setDraft] = useState(DEFAULT_DRAFT);
  const [copilotEnabled, setCopilotEnabled] = useState(true);
  const [backendStatus, setBackendStatus] = useState('checking');

  // 40-Minute Official IELTS Exam Timer
  const [secondsLeft, setSecondsLeft] = useState(40 * 60);
  const [isTimerRunning, setIsTimerRunning] = useState(false);

  useEffect(() => {
    let interval = null;
    if (isTimerRunning && secondsLeft > 0) {
      interval = setInterval(() => {
        setSecondsLeft((s) => s - 1);
      }, 1000);
    } else if (secondsLeft === 0) {
      setIsTimerRunning(false);
    }
    return () => clearInterval(interval);
  }, [isTimerRunning, secondsLeft]);

  const formatTimer = (secs) => {
    const mins = Math.floor(secs / 60);
    const remainingSecs = secs % 60;
    return `${mins.toString().padStart(2, '0')}:${remainingSecs.toString().padStart(2, '0')}`;
  };

  const resetTimer = () => {
    setSecondsLeft(40 * 60);
    setIsTimerRunning(false);
  };

  // Word statistics hook
  const wordStats = useWordCount(draft);

  // Autocomplete streaming hook
  const {
    suggestion,
    isStreaming,
    clearSuggestion,
    acceptSuggestion,
  } = useAutocomplete({
    question,
    draft,
    enabled: copilotEnabled,
    debounceMs: 400,
    maxTokens: 30,
  });

  // Verify backend connection on load
  useEffect(() => {
    checkBackendHealth().then((res) => {
      setBackendStatus(res.status === 'healthy' ? 'online' : 'offline');
    });
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-indigo-500/30 selection:text-white">
      
      {/* Top Navbar */}
      <header className="border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-xl sticky top-0 z-50 shadow-sm">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-8 h-16 flex items-center justify-between gap-4">
          
          {/* Brand Logo & Title */}
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-indigo-600 via-indigo-500 to-violet-500 flex items-center justify-center shadow-lg shadow-indigo-500/25 ring-1 ring-white/20">
              <Sparkles className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="font-extrabold text-base tracking-tight text-white">
                  IELTS Writing Copilot
                </h1>
                <span className="text-[10px] px-2 py-0.5 rounded-full bg-indigo-500/20 text-indigo-300 font-mono font-semibold border border-indigo-500/30">
                  Task 2
                </span>
              </div>
              <p className="text-[11px] text-slate-400 hidden sm:block">
                Context-Aware Assistant & Multi-Criteria Examiner
              </p>
            </div>
          </div>

          {/* Center: Official 40-Min Exam Timer */}
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/90 border border-slate-800/90 shadow-inner">
            <Timer className={`w-4 h-4 ${secondsLeft < 300 ? 'text-rose-400 animate-pulse' : 'text-indigo-400'}`} />
            <span className={`font-mono text-xs font-semibold ${secondsLeft < 300 ? 'text-rose-400' : 'text-slate-200'}`}>
              {formatTimer(secondsLeft)}
            </span>
            <button
              onClick={() => setIsTimerRunning(!isTimerRunning)}
              className="px-2 py-0.5 rounded-md text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 transition"
            >
              {isTimerRunning ? 'Pause' : 'Start'}
            </button>
            <button
              onClick={resetTimer}
              title="Reset 40-Min Timer"
              className="p-1 text-slate-400 hover:text-slate-200 transition"
            >
              <RotateCcw className="w-3 h-3" />
            </button>
          </div>

          {/* Right Controls: Copilot Toggle & Model Status */}
          <div className="flex items-center gap-3">
            <button
              onClick={() => setCopilotEnabled(!copilotEnabled)}
              className={`hidden md:flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium transition-all ${
                copilotEnabled
                  ? 'bg-indigo-500/20 text-indigo-300 border border-indigo-500/40 shadow-sm'
                  : 'bg-slate-900 text-slate-500 border border-slate-800 hover:text-slate-300'
              }`}
            >
              <Sparkles className={`w-3.5 h-3.5 ${copilotEnabled ? 'text-indigo-400' : 'text-slate-500'}`} />
              <span>Copilot: {copilotEnabled ? 'On' : 'Off'}</span>
            </button>

            {/* Model Status Pill */}
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900 border border-slate-800 text-xs">
              <span className={`w-2 h-2 rounded-full ${backendStatus === 'online' ? 'bg-emerald-400 animate-pulse shadow-sm shadow-emerald-400/50' : 'bg-rose-400'}`} />
              <span className="text-slate-300 font-mono text-[11px] hidden sm:inline">
                {backendStatus === 'online' ? 'Dual AI Online (Qwen + DeBERTa)' : 'Offline (Run backend)'}
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Spacious 12-Column Grid Layout */}
      <main className="max-w-[1440px] mx-auto px-4 sm:px-8 py-6 flex-1 w-full grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        
        {/* Left Column: Prompt & Essay Editor Canvas (7 cols = ~60% width) */}
        <div className="lg:col-span-7 flex flex-col w-full">
          {/* Prompt Header */}
          <PromptHeader
            question={question}
            onQuestionChange={setQuestion}
          />

          {/* Editor Canvas */}
          <div className="relative flex flex-col flex-1 w-full">
            <Editor
              draft={draft}
              onDraftChange={setDraft}
              suggestion={suggestion}
              onAcceptSuggestion={acceptSuggestion}
              onDismissSuggestion={clearSuggestion}
              isStreaming={isStreaming}
              wordStats={wordStats}
              copilotEnabled={copilotEnabled}
            />

            {/* Suggestion Notification Box */}
            <div className="mt-3">
              <SuggestionBox
                suggestion={suggestion}
                isStreaming={isStreaming}
                onAccept={() => setDraft(acceptSuggestion())}
                onDismiss={clearSuggestion}
              />
            </div>
          </div>
        </div>

        {/* Right Column: AI Essay Examiner & Assessment (5 cols = ~40% width, ~480px) */}
        <div className="lg:col-span-5 flex flex-col w-full sticky top-20">
          <ScoreCard
            question={question}
            draft={draft}
            wordCount={wordStats.wordCount}
          />
        </div>
      </main>
    </div>
  );
}

import React, { useRef, useEffect } from 'react';
import { Sparkles, Trash2, CheckCircle2, Clock } from 'lucide-react';

export function Editor({
  draft,
  onDraftChange,
  suggestion,
  onAcceptSuggestion,
  onDismissSuggestion,
  isStreaming,
  wordStats,
  copilotEnabled,
}) {
  const textareaRef = useRef(null);
  const overlayRef = useRef(null);

  // Sync scroll position between textarea and ghost overlay
  const handleScroll = () => {
    if (textareaRef.current && overlayRef.current) {
      overlayRef.current.scrollTop = textareaRef.current.scrollTop;
      overlayRef.current.scrollLeft = textareaRef.current.scrollLeft;
    }
  };

  // Keyboard shortcut listener: Tab to accept, Esc to dismiss
  const handleKeyDown = (e) => {
    if (e.key === 'Tab' && suggestion) {
      e.preventDefault(); // Prevent focus switching
      const newDraft = onAcceptSuggestion();
      onDraftChange(newDraft);
    } else if (e.key === 'Escape' && suggestion) {
      e.preventDefault();
      onDismissSuggestion();
    }
  };

  // Auto-focus editor on load
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.focus();
    }
  }, []);

  const readingTimeMins = Math.ceil((wordStats?.wordCount || 0) / 200);

  return (
    <div className="relative flex flex-col w-full h-[560px] bg-gradient-to-b from-slate-900/90 to-slate-950/95 border border-slate-800 rounded-2xl shadow-2xl focus-within:border-indigo-500/60 focus-within:ring-2 focus-within:ring-indigo-500/10 transition-all duration-300 overflow-hidden">
      
      {/* Editor Main Canvas Area */}
      <div className="relative flex-1 w-full overflow-hidden">
        {/* Ghost-Text Overlay Layer (Renders beneath transparent textarea) */}
        <div
          ref={overlayRef}
          aria-hidden="true"
          className="absolute inset-0 p-6 font-sans text-[15px] sm:text-base leading-[1.8] tracking-normal whitespace-pre-wrap break-words pointer-events-none overflow-y-auto select-none"
          style={{ fontKerning: 'normal' }}
        >
          {/* User's typed text rendered in invisible ink */}
          <span className="invisible opacity-0">{draft}</span>

          {/* Ghost continuation rendered in elegant gradient highlight */}
          {suggestion && (
            <span className="text-indigo-300/80 italic bg-indigo-500/10 px-1 py-0.5 rounded border border-indigo-500/20 shadow-sm transition-opacity duration-200">
              {suggestion}
            </span>
          )}
        </div>

        {/* Interactive Textarea Layer */}
        <textarea
          ref={textareaRef}
          value={draft}
          onChange={(e) => onDraftChange(e.target.value)}
          onKeyDown={handleKeyDown}
          onScroll={handleScroll}
          placeholder="Begin composing your IELTS Task 2 response here... 

Tip: As you write, Qwen Copilot will generate context-aware Band 8+ academic completions. When ghost text appears, press Tab ⇥ to accept or Esc to dismiss."
          spellCheck="true"
          className="relative z-10 w-full h-full p-6 bg-transparent text-slate-100 placeholder-slate-600/80 font-sans text-[15px] sm:text-base leading-[1.8] tracking-normal resize-none focus:outline-none caret-indigo-400 overflow-y-auto selection:bg-indigo-500/30"
          style={{ fontKerning: 'normal' }}
        />
      </div>

      {/* Modern Status Footer Bar inside Editor Container */}
      <div className="h-12 border-t border-slate-800/80 bg-slate-950/80 px-4 sm:px-6 flex items-center justify-between text-xs text-slate-400 select-none">
        {/* Left: Word count & Target Status */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5 font-medium">
            <span className="text-slate-400">Words:</span>
            <span className={`font-mono font-bold ${wordStats?.isTargetReached ? 'text-emerald-400' : 'text-amber-400'}`}>
              {wordStats?.wordCount || 0}
            </span>
            <span className="text-slate-500 font-mono">/ 250 min</span>
          </div>

          <span className="text-slate-700 hidden sm:inline">|</span>

          {/* Quick Target Pill */}
          <div className="hidden sm:flex items-center gap-1">
            {wordStats?.isTargetReached ? (
              <span className="flex items-center gap-1 text-[11px] text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded-full border border-emerald-500/20">
                <CheckCircle2 className="w-3 h-3" />
                Target Reached
              </span>
            ) : (
              <span className="text-[11px] text-amber-400 bg-amber-500/10 px-2 py-0.5 rounded-full border border-amber-500/20">
                {250 - (wordStats?.wordCount || 0)} words needed
              </span>
            )}
          </div>
        </div>

        {/* Right: Copilot status & Reading Time */}
        <div className="flex items-center gap-3 sm:gap-4 text-[11px]">
          <div className="hidden md:flex items-center gap-1.5 text-slate-500">
            <Clock className="w-3.5 h-3.5" />
            <span>~{readingTimeMins} min read</span>
          </div>

          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-900 border border-slate-800">
            <Sparkles className={`w-3 h-3 ${copilotEnabled ? 'text-indigo-400' : 'text-slate-500'}`} />
            <span className={copilotEnabled ? 'text-indigo-300 font-medium' : 'text-slate-500'}>
              {copilotEnabled ? (isStreaming ? 'Generating...' : 'Copilot Ready (Tab ⇥)') : 'Copilot Off'}
            </span>
          </div>

          {draft.length > 0 && (
            <button
              onClick={() => {
                if (window.confirm('Clear current essay draft?')) {
                  onDraftChange('');
                }
              }}
              className="text-slate-500 hover:text-rose-400 transition"
              title="Clear Essay"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

import React, { useState } from 'react';
import { BookOpen, ChevronDown, Shuffle, Edit3, Check, Sparkles } from 'lucide-react';

export const IELTS_SAMPLE_TOPICS = [
  {
    category: "Society & Education",
    type: "Agree / Disagree",
    question: "Some people believe that unpaid community service should be a compulsory part of high school programmes. To what extent do you agree or disagree?"
  },
  {
    category: "Education & Economy",
    type: "Opinion Essay",
    question: "Some people believe that university education should be free for everyone. To what extent do you agree or disagree?"
  },
  {
    category: "Culture & Globalization",
    type: "Positive / Negative",
    question: "In many countries, traditional customs and cultural practices are disappearing. Is this a positive or negative development?"
  },
  {
    category: "Technology & Youth",
    type: "Causes & Solutions",
    question: "The increasing use of social media is replacing face-to-face interaction among young people. What are the causes of this, and what solutions can be offered?"
  },
  {
    category: "Environment & Policy",
    type: "Agree / Disagree",
    question: "Some people think that strict government regulations are the only effective way to combat global environmental pollution. To what extent do you agree or disagree?"
  },
  {
    category: "Work & Modern Life",
    type: "Discuss Both Views",
    question: "Some people think that technological advances have made life easier and more convenient, while others argue that they have made life more stressful. Discuss both views and give your opinion."
  }
];

export function PromptHeader({ question, onQuestionChange }) {
  const [isOpen, setIsOpen] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [tempQuestion, setTempQuestion] = useState(question);

  const handleSelect = (topic) => {
    onQuestionChange(topic.question);
    setTempQuestion(topic.question);
    setIsOpen(false);
  };

  const handleRandom = () => {
    const remaining = IELTS_SAMPLE_TOPICS.filter(t => t.question !== question);
    const randomTopic = remaining[Math.floor(Math.random() * remaining.length)];
    if (randomTopic) {
      onQuestionChange(randomTopic.question);
      setTempQuestion(randomTopic.question);
    }
  };

  const handleSaveCustom = () => {
    if (tempQuestion.trim()) {
      onQuestionChange(tempQuestion.trim());
    }
    setIsEditing(false);
  };

  const currentTopic = IELTS_SAMPLE_TOPICS.find(t => t.question === question) || {
    category: "Custom Topic",
    type: "Task 2 Writing"
  };

  return (
    <div className="relative mb-5 bg-gradient-to-b from-slate-900/90 to-slate-900/60 border border-slate-800/80 rounded-2xl p-5 shadow-xl backdrop-blur-md">
      {/* Top Meta Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-indigo-500/10 border border-indigo-500/20 text-indigo-400 font-semibold text-[11px] tracking-wide uppercase">
            <BookOpen className="w-3.5 h-3.5" />
            <span>IELTS Academic Task 2</span>
          </div>
          <span className="text-[11px] px-2.5 py-1 rounded-md bg-slate-800/80 text-slate-300 font-medium border border-slate-700/50">
            {currentTopic.type}
          </span>
          <span className="text-slate-500 text-xs hidden sm:inline">•</span>
          <span className="text-slate-400 text-xs hidden sm:inline font-medium">
            {currentTopic.category}
          </span>
        </div>

        {/* Action Controls */}
        <div className="flex items-center gap-2">
          <button
            onClick={handleRandom}
            title="Load random topic"
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700/80 border border-slate-700/60 text-slate-300 text-xs font-medium transition active:scale-95"
          >
            <Shuffle className="w-3.5 h-3.5 text-slate-400" />
            <span className="hidden sm:inline">Shuffle</span>
          </button>

          <button
            onClick={() => setIsOpen(!isOpen)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-indigo-600/20 hover:bg-indigo-600/30 border border-indigo-500/40 text-indigo-300 text-xs font-medium transition active:scale-95"
          >
            <span>Choose Topic</span>
            <ChevronDown className={`w-3.5 h-3.5 transition-transform duration-200 ${isOpen ? 'rotate-180' : ''}`} />
          </button>

          <button
            onClick={() => {
              if (isEditing) handleSaveCustom();
              else {
                setTempQuestion(question);
                setIsEditing(true);
              }
            }}
            className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 border border-slate-700 text-slate-300 transition"
            title={isEditing ? "Save Prompt" : "Edit Prompt"}
          >
            {isEditing ? <Check className="w-4 h-4 text-emerald-400" /> : <Edit3 className="w-4 h-4 text-slate-400" />}
          </button>
        </div>
      </div>

      {/* Dropdown Menu for Sample Topics */}
      {isOpen && (
        <div className="absolute left-0 right-0 top-full mt-2 z-30 p-2 bg-slate-900/95 border border-slate-700/80 rounded-xl shadow-2xl backdrop-blur-xl animate-in fade-in slide-in-from-top-2 duration-200">
          <div className="px-3 py-2 text-[11px] font-semibold text-slate-400 uppercase tracking-wider border-b border-slate-800 mb-1">
            Official IELTS Cambridge Prompts
          </div>
          <div className="space-y-1 max-h-64 overflow-y-auto pr-1">
            {IELTS_SAMPLE_TOPICS.map((topic, i) => (
              <button
                key={i}
                onClick={() => handleSelect(topic)}
                className={`w-full text-left p-2.5 rounded-lg text-xs transition flex flex-col gap-1 ${
                  topic.question === question
                    ? 'bg-indigo-600/20 border border-indigo-500/30 text-indigo-200'
                    : 'hover:bg-slate-800/60 text-slate-300 border border-transparent'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-indigo-400 text-[11px]">{topic.category}</span>
                  <span className="text-[10px] text-slate-400 px-1.5 py-0.5 rounded bg-slate-800/80">{topic.type}</span>
                </div>
                <p className="line-clamp-2 text-slate-300 leading-snug">{topic.question}</p>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Prompt Body */}
      {isEditing ? (
        <div className="mt-2">
          <textarea
            value={tempQuestion}
            onChange={(e) => setTempQuestion(e.target.value)}
            rows={2}
            className="w-full p-3 text-sm bg-slate-950/80 border border-indigo-500/50 rounded-xl text-slate-100 focus:outline-none focus:ring-1 focus:ring-indigo-500 resize-none font-sans"
            placeholder="Type your IELTS Task 2 question here..."
          />
          <div className="flex justify-end gap-2 mt-2">
            <button
              onClick={() => setIsEditing(false)}
              className="px-3 py-1 text-xs text-slate-400 hover:text-slate-200"
            >
              Cancel
            </button>
            <button
              onClick={handleSaveCustom}
              className="px-3 py-1 text-xs bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg font-medium"
            >
              Apply Prompt
            </button>
          </div>
        </div>
      ) : (
        <p className="text-slate-100 text-sm sm:text-base font-medium leading-relaxed select-text">
          "{question}"
        </p>
      )}
    </div>
  );
}

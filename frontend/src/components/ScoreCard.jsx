import React, { useState } from 'react';
import { 
  Award, 
  Sparkles, 
  CheckCircle2, 
  AlertTriangle, 
  RotateCw, 
  Zap, 
  ChevronRight, 
  BookOpen, 
  ShieldCheck,
  TrendingUp,
  FileText
} from 'lucide-react';
import { scoreEssay } from '../services/api';

export function ScoreCard({ question, draft, wordCount }) {
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('breakdown'); // 'breakdown' | 'rubric'

  const handleEvaluate = async () => {
    const words = (draft || '').trim().split(/\s+/).filter(Boolean);
    if (words.length < 20) {
      setError('Please write at least 20 words to evaluate (250+ recommended for official IELTS Task 2).');
      return;
    }

    setError(null);
    setIsEvaluating(true);

    try {
      const data = await scoreEssay({ question, essay: draft });
      setResult(data);
    } catch (err) {
      console.error('Failed to score essay:', err);
      setError(err.message || 'Scoring request failed. Ensure backend is running.');
    } finally {
      setIsEvaluating(false);
    }
  };

  const getCEFR = (band) => {
    if (band >= 8.5) return { level: 'C2', label: 'Expert User', color: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20' };
    if (band >= 7.0) return { level: 'C1', label: 'Good User', color: 'text-indigo-400 bg-indigo-500/10 border-indigo-500/20' };
    if (band >= 6.0) return { level: 'B2', label: 'Competent User', color: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/20' };
    if (band >= 5.0) return { level: 'B1', label: 'Modest User', color: 'text-amber-400 bg-amber-500/10 border-amber-500/20' };
    return { level: 'A2', label: 'Limited User', color: 'text-rose-400 bg-rose-500/10 border-rose-500/20' };
  };

  const criteriaList = result ? [
    {
      code: 'TR',
      title: 'Task Response',
      band: result.task_response.band,
      raw: result.task_response.raw,
      desc: result.task_response.description,
      accent: 'indigo',
      barColor: 'from-indigo-500 to-violet-500',
      badgeColor: 'text-indigo-300 bg-indigo-500/10 border-indigo-500/30'
    },
    {
      code: 'CC',
      title: 'Coherence & Cohesion',
      band: result.coherence_cohesion.band,
      raw: result.coherence_cohesion.raw,
      desc: result.coherence_cohesion.description,
      accent: 'cyan',
      barColor: 'from-cyan-500 to-blue-500',
      badgeColor: 'text-cyan-300 bg-cyan-500/10 border-cyan-500/30'
    },
    {
      code: 'LR',
      title: 'Lexical Resource',
      band: result.lexical_resource.band,
      raw: result.lexical_resource.raw,
      desc: result.lexical_resource.description,
      accent: 'emerald',
      barColor: 'from-emerald-500 to-teal-500',
      badgeColor: 'text-emerald-300 bg-emerald-500/10 border-emerald-500/30'
    },
    {
      code: 'GRA',
      title: 'Grammatical Range',
      band: result.grammatical_range.band,
      raw: result.grammatical_range.raw,
      desc: result.grammatical_range.description,
      accent: 'amber',
      barColor: 'from-amber-500 to-orange-500',
      badgeColor: 'text-amber-300 bg-amber-500/10 border-amber-500/30'
    },
  ] : [];

  return (
    <div className="bg-gradient-to-b from-slate-900/90 to-slate-950/90 border border-slate-800/90 rounded-2xl p-5 shadow-2xl backdrop-blur-md flex flex-col gap-5">
      
      {/* Panel Top Header */}
      <div className="flex items-center justify-between pb-3 border-b border-slate-800">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-tr from-indigo-500 to-violet-600 flex items-center justify-center shadow-md shadow-indigo-500/20">
            <Award className="w-4 h-4 text-white" />
          </div>
          <div>
            <h3 className="font-bold text-sm text-slate-100 flex items-center gap-2">
              Examiner Assessment
            </h3>
            <p className="text-[11px] text-slate-400">DeBERTa-v3 Multi-Criteria Engine</p>
          </div>
        </div>

        {/* Tab switchers if result exists */}
        {result && (
          <div className="flex items-center p-0.5 rounded-lg bg-slate-950/80 border border-slate-800 text-[11px] font-medium">
            <button
              onClick={() => setActiveTab('breakdown')}
              className={`px-2.5 py-1 rounded-md transition ${activeTab === 'breakdown' ? 'bg-indigo-600 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'}`}
            >
              Scores
            </button>
            <button
              onClick={() => setActiveTab('rubric')}
              className={`px-2.5 py-1 rounded-md transition ${activeTab === 'rubric' ? 'bg-indigo-600 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'}`}
            >
              Rubrics
            </button>
          </div>
        )}
      </div>

      {/* Primary Call to Action Button */}
      <button
        onClick={handleEvaluate}
        disabled={isEvaluating}
        className={`relative w-full py-3 px-5 rounded-xl font-semibold text-xs tracking-wide flex items-center justify-center gap-2.5 transition-all duration-300 shadow-xl overflow-hidden group ${
          isEvaluating
            ? 'bg-slate-800 text-indigo-300 border border-indigo-500/30 cursor-not-allowed'
            : 'bg-gradient-to-r from-indigo-600 via-indigo-500 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white shadow-indigo-600/25 active:scale-[0.99]'
        }`}
      >
        {isEvaluating ? (
          <>
            <RotateCw className="w-4 h-4 animate-spin text-indigo-300" />
            <span>Analyzing All 4 IELTS Criteria...</span>
          </>
        ) : (
          <>
            <Sparkles className="w-4 h-4 text-indigo-200 group-hover:rotate-12 transition-transform duration-300" />
            <span>{result ? 'Re-Score Revised Draft' : 'Score My Essay'}</span>
          </>
        )}
      </button>

      {/* Error Banner */}
      {error && (
        <div className="p-3.5 rounded-xl bg-rose-500/10 border border-rose-500/25 text-rose-300 text-xs flex items-start gap-2.5 animate-in fade-in duration-200">
          <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <p className="leading-relaxed">{error}</p>
        </div>
      )}

      {/* Empty State before evaluation */}
      {!result && !error && (
        <div className="p-4 rounded-xl bg-slate-950/50 border border-slate-800/80 text-xs text-slate-300 space-y-3">
          <div className="flex items-center gap-2 font-semibold text-slate-200">
            <BookOpen className="w-4 h-4 text-indigo-400" />
            <span>How Automated Scoring Works</span>
          </div>
          <p className="text-[12px] text-slate-400 leading-relaxed">
            Our fine-tuned <strong className="text-slate-200">DeBERTa-v3 neural model</strong> evaluates your essay simultaneously against official Cambridge IELTS examiner guidelines:
          </p>
          <div className="grid grid-cols-2 gap-2 text-[11px] font-mono text-slate-400 pt-1">
            <div className="p-2 rounded-lg bg-slate-900 border border-slate-800">
              <span className="text-indigo-400 font-bold block mb-0.5">TR</span> Task Response
            </div>
            <div className="p-2 rounded-lg bg-slate-900 border border-slate-800">
              <span className="text-cyan-400 font-bold block mb-0.5">CC</span> Coherence & Cohesion
            </div>
            <div className="p-2 rounded-lg bg-slate-900 border border-slate-800">
              <span className="text-emerald-400 font-bold block mb-0.5">LR</span> Lexical Resource
            </div>
            <div className="p-2 rounded-lg bg-slate-900 border border-slate-800">
              <span className="text-amber-400 font-bold block mb-0.5">GRA</span> Grammatical Range
            </div>
          </div>
        </div>
      )}

      {/* Results View */}
      {result && activeTab === 'breakdown' && (
        <div className="space-y-4 animate-in fade-in slide-in-from-bottom-2 duration-300">
          
          {/* Hero Overall Band Score Card */}
          <div className="relative p-5 rounded-2xl bg-gradient-to-br from-indigo-950/70 via-slate-900 to-violet-950/40 border border-indigo-500/30 shadow-lg overflow-hidden">
            <div className="relative z-10 flex items-center justify-between">
              <div>
                <span className="text-[11px] font-bold tracking-wider text-indigo-300 uppercase block mb-1">
                  Overall IELTS Band
                </span>
                <div className="flex items-baseline gap-2">
                  <span className="text-4xl font-black text-white tracking-tight">
                    Band {result.overall_band.toFixed(1)}
                  </span>
                  <span className="text-xs text-slate-400 font-mono">
                    (raw: {result.overall_raw.toFixed(2)})
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2 mt-3">
                  {/* CEFR Level Tag */}
                  {(() => {
                    const cefr = getCEFR(result.overall_band);
                    return (
                      <span className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full border ${cefr.color}`}>
                        {cefr.level} • {cefr.label}
                      </span>
                    );
                  })()}

                  {/* Word count check */}
                  <span className={`text-[11px] font-medium px-2.5 py-0.5 rounded-full border ${
                    result.meets_word_count 
                      ? 'text-emerald-300 bg-emerald-500/10 border-emerald-500/20' 
                      : 'text-amber-300 bg-amber-500/10 border-amber-500/20'
                  }`}>
                    {result.word_count} words {result.meets_word_count ? '• 250+ Met' : '• ⚠️ < 250'}
                  </span>
                </div>
              </div>

              {/* Large Radial Badge */}
              <div className="w-18 h-18 sm:w-20 sm:h-20 rounded-2xl bg-indigo-500/10 border-2 border-indigo-500/40 flex flex-col items-center justify-center shadow-lg shadow-indigo-500/20 p-2 shrink-0">
                <span className="text-2xl sm:text-3xl font-black text-indigo-200 leading-none">
                  {result.overall_band.toFixed(1)}
                </span>
                <span className="text-[10px] font-bold text-indigo-400 tracking-wider uppercase mt-1">
                  IELTS
                </span>
              </div>
            </div>

            {/* Word count penalty notice if under 250 words */}
            {!result.meets_word_count && (
              <div className="mt-3 pt-3 border-t border-indigo-500/20 text-[11px] text-amber-300/90 flex items-center gap-1.5 leading-relaxed">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                <span>Examiners deduct marks on Task Response when under 250 words. Add {250 - result.word_count} words!</span>
              </div>
            )}
          </div>

          {/* Criteria Breakdown Cards */}
          <div className="space-y-3">
            <div className="flex items-center justify-between text-xs font-semibold text-slate-300 px-1">
              <span>Official 4 Criteria Breakdown</span>
              <span className="text-[11px] text-slate-500 font-mono">Scale 0 - 9.0</span>
            </div>

            {criteriaList.map((crit) => (
              <div
                key={crit.code}
                className="p-3.5 rounded-xl bg-slate-950/60 border border-slate-800/80 hover:border-slate-700/60 transition-all shadow-sm"
              >
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-2">
                    <span className={`text-[10px] font-bold font-mono px-2 py-0.5 rounded border ${crit.badgeColor}`}>
                      {crit.code}
                    </span>
                    <span className="text-xs font-semibold text-slate-200">
                      {crit.title}
                    </span>
                  </div>

                  <div className="flex items-baseline gap-1.5 font-mono">
                    <span className="text-xs font-bold text-white">
                      Band {crit.band.toFixed(1)}
                    </span>
                    <span className="text-[10px] text-slate-500">
                      ({crit.raw.toFixed(2)})
                    </span>
                  </div>
                </div>

                {/* Progress bar */}
                <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden mb-2">
                  <div
                    className={`h-full bg-gradient-to-r ${crit.barColor} rounded-full transition-all duration-700 ease-out`}
                    style={{ width: `${Math.min(100, (crit.band / 9.0) * 100)}%` }}
                  />
                </div>

                {/* Descriptor explanation */}
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  {crit.desc}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Rubrics Tab */}
      {result && activeTab === 'rubric' && (
        <div className="space-y-3 text-xs animate-in fade-in duration-200">
          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
            <span className="font-semibold text-indigo-300 block mb-1">Targeting Band 8.0+?</span>
            <ul className="text-slate-400 text-[11px] space-y-1.5 list-disc list-inside leading-relaxed">
              <li><strong className="text-slate-200">Task Response:</strong> Address all prompt aspects with fully extended and supported ideas.</li>
              <li><strong className="text-slate-200">Coherence:</strong> Sequence information logically with varied and seamless transitions.</li>
              <li><strong className="text-slate-200">Lexical:</strong> Skillfully use uncommon lexical items and sophisticated collocations.</li>
              <li><strong className="text-slate-200">Grammar:</strong> Produce wide variety of error-free complex sentences.</li>
            </ul>
          </div>
        </div>
      )}
    </div>
  );
}

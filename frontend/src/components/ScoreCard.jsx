import React, { useState } from 'react';
import { 
  Award, 
  Sparkles, 
  CheckCircle2, 
  AlertCircle, 
  RotateCw, 
  Zap, 
  BarChart3,
  BookOpen,
  HelpCircle 
} from 'lucide-react';
import { scoreEssay } from '../services/api';

export function ScoreCard({ question, draft, wordCount }) {
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleEvaluate = async () => {
    if (!draft || draft.trim().split(/\s+/).length < 20) {
      setError('Please write at least 20 words to evaluate (250+ recommended for official IELTS).');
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

  const criteriaList = result ? [
    {
      code: 'TR',
      title: 'Task Response',
      band: result.task_response.band,
      raw: result.task_response.raw,
      desc: result.task_response.description,
      color: 'from-blue-500 to-cyan-400',
    },
    {
      code: 'CC',
      title: 'Coherence & Cohesion',
      band: result.coherence_cohesion.band,
      raw: result.coherence_cohesion.raw,
      desc: result.coherence_cohesion.description,
      color: 'from-emerald-500 to-teal-400',
    },
    {
      code: 'LR',
      title: 'Lexical Resource',
      band: result.lexical_resource.band,
      raw: result.lexical_resource.raw,
      desc: result.lexical_resource.description,
      color: 'from-violet-500 to-purple-400',
    },
    {
      code: 'GRA',
      title: 'Grammatical Range',
      band: result.grammatical_range.band,
      raw: result.grammatical_range.raw,
      desc: result.grammatical_range.description,
      color: 'from-amber-500 to-orange-400',
    },
  ] : [];

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl flex flex-col gap-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <h3 className="font-semibold text-sm text-slate-200 flex items-center gap-2">
          <Award className="w-4 h-4 text-indigo-400" />
          AI Essay Assessment
        </h3>
        <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-800 text-slate-400 border border-slate-700/60">
          DeBERTa-v3
        </span>
      </div>

      {/* Evaluate Action Button */}
      <button
        onClick={handleEvaluate}
        disabled={isEvaluating}
        className={`w-full py-2.5 px-4 rounded-xl font-medium text-xs flex items-center justify-center gap-2 transition-all duration-200 shadow-lg ${
          isEvaluating
            ? 'bg-indigo-950 text-indigo-300 border border-indigo-800/60 cursor-not-allowed'
            : 'bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 text-white shadow-indigo-600/20 active:scale-[0.99]'
        }`}
      >
        {isEvaluating ? (
          <>
            <RotateCw className="w-4 h-4 animate-spin text-indigo-300" />
            <span>Analyzing 4 IELTS Criteria...</span>
          </>
        ) : (
          <>
            <Sparkles className="w-4 h-4 text-indigo-200" />
            <span>{result ? 'Re-Evaluate Essay' : 'Score My Essay'}</span>
          </>
        )}
      </button>

      {/* Error Message */}
      {error && (
        <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <p className="leading-relaxed">{error}</p>
        </div>
      )}

      {/* Results View */}
      {result && (
        <div className="space-y-4 pt-1 animate-in fade-in duration-300">
          {/* Overall Band Card */}
          <div className="p-4 rounded-xl bg-gradient-to-br from-indigo-950/60 to-slate-900 border border-indigo-500/30 flex items-center justify-between">
            <div>
              <span className="text-[11px] font-medium text-indigo-300 tracking-wide uppercase block">
                Overall Predicted Band
              </span>
              <div className="flex items-baseline gap-2 mt-0.5">
                <span className="text-3xl font-extrabold text-white tracking-tight">
                  Band {result.overall_band.toFixed(1)}
                </span>
                <span className="text-xs text-slate-400 font-mono">
                  (raw: {result.overall_raw.toFixed(2)})
                </span>
              </div>
              <div className="flex items-center gap-2 mt-2 text-[11px] text-slate-400">
                <span className="flex items-center gap-1 font-mono">
                  <Zap className="w-3 h-3 text-amber-400" />
                  {result.evaluation_time_ms}ms
                </span>
                <span>•</span>
                <span className={result.meets_word_count ? 'text-emerald-400' : 'text-amber-400'}>
                  {result.word_count} words ({result.meets_word_count ? '✅ 250+ Met' : '⚠️ < 250 words'})
                </span>
              </div>
            </div>

            {/* Glowing Badge */}
            <div className="w-16 h-16 rounded-2xl bg-indigo-500/10 border-2 border-indigo-500/40 flex items-center justify-center shadow-lg shadow-indigo-500/10">
              <span className="text-2xl font-black text-indigo-300">
                {result.overall_band.toFixed(1)}
              </span>
            </div>
          </div>

          {/* Criteria Breakdown */}
          <div className="space-y-2.5">
            <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider block">
              Official Criteria Breakdown
            </span>

            {criteriaList.map((crit) => (
              <div
                key={crit.code}
                className="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80 hover:border-slate-700/60 transition-colors"
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-xs font-semibold text-slate-200">
                    {crit.title}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <span className="text-xs font-bold text-indigo-300 font-mono">
                      Band {crit.band.toFixed(1)}
                    </span>
                    <span className="text-[10px] text-slate-500 font-mono">
                      ({crit.raw.toFixed(2)})
                    </span>
                  </div>
                </div>

                {/* Progress bar out of 9.0 */}
                <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden mb-2">
                  <div
                    className={`h-full bg-gradient-to-r ${crit.color} rounded-full transition-all duration-500`}
                    style={{ width: `${Math.min(100, (crit.band / 9.0) * 100)}%` }}
                  />
                </div>

                {/* Band descriptor feedback */}
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  {crit.desc}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Empty State Help */}
      {!result && !error && (
        <div className="p-3 rounded-xl bg-slate-950/40 border border-slate-800/60 text-slate-400 text-xs">
          <p className="leading-relaxed text-[11px]">
            Write or paste your essay in the editor and click <strong className="text-slate-200">Score My Essay</strong>. Our fine-tuned DeBERTa model evaluates all 4 criteria simultaneously in milliseconds.
          </p>
        </div>
      )}
    </div>
  );
}

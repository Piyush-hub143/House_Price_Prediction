import { useEffect, useMemo, useState } from 'react';
import confetti from 'canvas-confetti';

const MAX_GUESSES = 6;
const WORD_LENGTH = 5;

const ANSWER_BY_PATH = {
  '/gf': 'QUEEN',
  '/sis': 'POWER'
};

const KEY_ROWS = ['QWERTYUIOP', 'ASDFGHJKL', 'ZXCVBNM'];

const getAnswerForPath = (pathname) => ANSWER_BY_PATH[pathname] ?? 'QUEEN';

const evaluateGuess = (guess, answer) => {
  const status = Array(WORD_LENGTH).fill('absent');
  const answerChars = answer.split('');
  const guessChars = guess.split('');

  guessChars.forEach((char, idx) => {
    if (char === answerChars[idx]) {
      status[idx] = 'correct';
      answerChars[idx] = null;
      guessChars[idx] = null;
    }
  });

  guessChars.forEach((char, idx) => {
    if (!char) return;
    const foundIndex = answerChars.indexOf(char);
    if (foundIndex !== -1) {
      status[idx] = 'present';
      answerChars[foundIndex] = null;
    }
  });

  return status;
};

const getTileClasses = (state) => {
  if (state === 'correct') return 'border-emerald-500 bg-emerald-500 text-white';
  if (state === 'present') return 'border-amber-500 bg-amber-500 text-white';
  if (state === 'absent') return 'border-slate-500 bg-slate-500 text-white';
  return 'border-slate-300 bg-white text-slate-900';
};

const getKeyColorClass = (status) => {
  if (status === 'correct') return 'bg-emerald-500 text-white';
  if (status === 'present') return 'bg-amber-500 text-white';
  if (status === 'absent') return 'bg-slate-500 text-white';
  return 'bg-slate-200 text-slate-900';
};

export default function App() {
  const answer = useMemo(() => getAnswerForPath(window.location.pathname), []);
  const [guesses, setGuesses] = useState([]);
  const [currentGuess, setCurrentGuess] = useState('');
  const [guessStates, setGuessStates] = useState([]);
  const [keyboardState, setKeyboardState] = useState({});
  const [gameState, setGameState] = useState('playing');

  const applyKey = (key) => {
    if (gameState !== 'playing') return;

    if (key === 'ENTER') {
      if (currentGuess.length !== WORD_LENGTH || guesses.length >= MAX_GUESSES) return;
      const normalizedGuess = currentGuess.toUpperCase();
      const evaluation = evaluateGuess(normalizedGuess, answer);

      setGuesses((prev) => [...prev, normalizedGuess]);
      setGuessStates((prev) => [...prev, evaluation]);
      setKeyboardState((prev) => {
        const next = { ...prev };
        normalizedGuess.split('').forEach((char, idx) => {
          const newState = evaluation[idx];
          const currentState = next[char];
          if (currentState === 'correct') return;
          if (currentState === 'present' && newState === 'absent') return;
          next[char] = newState;
        });
        return next;
      });
      setCurrentGuess('');

      if (normalizedGuess === answer) {
        setGameState('won');
      } else if (guesses.length + 1 >= MAX_GUESSES) {
        setGameState('lost');
      }
      return;
    }

    if (key === 'BACKSPACE') {
      setCurrentGuess((prev) => prev.slice(0, -1));
      return;
    }

    if (/^[A-Z]$/.test(key) && currentGuess.length < WORD_LENGTH) {
      setCurrentGuess((prev) => `${prev}${key}`);
    }
  };

  useEffect(() => {
    const handleKeyDown = (event) => {
      const key = event.key.toUpperCase();
      if (key === 'ENTER' || key === 'BACKSPACE' || /^[A-Z]$/.test(key)) {
        event.preventDefault();
        applyKey(key);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  });

  useEffect(() => {
    if (gameState === 'won') {
      confetti({
        particleCount: 120,
        spread: 70,
        origin: { y: 0.6 }
      });
    }
  }, [gameState]);

  const rows = Array.from({ length: MAX_GUESSES }, (_, rowIndex) => {
    const guessedWord = guesses[rowIndex];
    const isCurrentRow = rowIndex === guesses.length;
    const letters = guessedWord
      ? guessedWord.split('')
      : isCurrentRow
      ? currentGuess.padEnd(WORD_LENGTH).split('')
      : Array(WORD_LENGTH).fill('');

    return { letters, state: guessStates[rowIndex] };
  });

  return (
    <main className="mx-auto flex min-h-screen w-full max-w-md flex-col items-center px-3 py-5">
      <h1 className="mb-1 text-2xl font-bold tracking-wide text-slate-900">Women&apos;s Day Wordle</h1>
      <p className="mb-4 text-sm text-slate-600">Guess the 5-letter word in 6 tries.</p>

      <section className="mb-6 grid gap-2">
        {rows.map((row, rowIndex) => (
          <div key={`row-${rowIndex}`} className="grid grid-cols-5 gap-2">
            {row.letters.map((letter, colIndex) => {
              const state = row.state?.[colIndex];
              return (
                <div
                  key={`cell-${rowIndex}-${colIndex}`}
                  className={`tile-flip flex h-14 w-14 items-center justify-center rounded-md border-2 text-2xl font-bold uppercase ${getTileClasses(
                    state
                  )}`}
                  style={{ animationDelay: `${colIndex * 130}ms` }}
                >
                  {letter}
                </div>
              );
            })}
          </div>
        ))}
      </section>

      <section className="w-full space-y-2">
        {KEY_ROWS.map((row) => (
          <div key={row} className="flex justify-center gap-1.5">
            {row.split('').map((key) => (
              <button
                key={key}
                onClick={() => applyKey(key)}
                className={`h-11 flex-1 rounded-md text-sm font-semibold ${getKeyColorClass(keyboardState[key])}`}
              >
                {key}
              </button>
            ))}
          </div>
        ))}
        <div className="flex justify-center gap-1.5">
          <button
            onClick={() => applyKey('ENTER')}
            className="h-11 flex-[1.5] rounded-md bg-slate-300 text-sm font-semibold text-slate-900"
          >
            Enter
          </button>
          <button
            onClick={() => applyKey('BACKSPACE')}
            className="h-11 flex-[1.5] rounded-md bg-slate-300 text-sm font-semibold text-slate-900"
          >
            Backspace
          </button>
        </div>
      </section>

      {gameState === 'lost' && (
        <p className="mt-4 rounded bg-rose-100 px-3 py-2 text-sm font-medium text-rose-700">
          Out of guesses. The answer was {answer}.
        </p>
      )}

      {gameState === 'won' && (
        <div className="fixed inset-0 z-20 flex items-center justify-center bg-slate-900/50 px-4">
          <div className="w-full max-w-xs rounded-xl bg-white p-5 text-center shadow-lg">
            <h2 className="text-xl font-bold text-slate-900">Happy Women&apos;s Day</h2>
            <p className="mt-2 text-sm text-slate-600">You solved it in {guesses.length} guesses.</p>
          </div>
        </div>
      )}
    </main>
  );
}

import { useEffect, useRef, useState } from 'react';
import { Mic, MicOff } from 'lucide-react';

interface SpeechRecognitionResultLike {
  isFinal: boolean;
  0: { transcript: string };
}

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionErrorEventLike {
  error: string;
}

interface SpeechRecognitionInstance {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

type SpeechRecognitionConstructor = new () => SpeechRecognitionInstance;

function getSpeechRecognitionCtor(): SpeechRecognitionConstructor | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    SpeechRecognition?: SpeechRecognitionConstructor;
    webkitSpeechRecognition?: SpeechRecognitionConstructor;
  };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null;
}

interface VoiceInputButtonProps {
  onTranscript: (text: string) => void;
  disabled?: boolean;
  className?: string;
}

export function VoiceInputButton({
  onTranscript,
  disabled = false,
  className = '',
}: VoiceInputButtonProps) {
  const ctor = getSpeechRecognitionCtor();
  const isSupported = ctor !== null;
  const [listening, setListening] = useState(false);
  const [errorHint, setErrorHint] = useState<string | null>(null);
  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);

  useEffect(() => {
    return () => {
      recognitionRef.current?.abort();
      recognitionRef.current = null;
    };
  }, []);

  const toggleListening = () => {
    if (!ctor || disabled) return;

    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
      return;
    }

    setErrorHint(null);
    const recognition = new ctor();
    recognition.lang = navigator.language || 'en-US';
    recognition.interimResults = true;
    recognition.continuous = false;

    recognition.onresult = (event: SpeechRecognitionEventLike) => {
      let combined = '';
      for (let i = 0; i < event.results.length; i += 1) {
        combined += event.results[i][0].transcript;
      }
      const trimmed = combined.trim();
      if (trimmed) {
        onTranscript(trimmed);
      }
    };

    recognition.onerror = (event: SpeechRecognitionErrorEventLike) => {
      setListening(false);
      if (event.error === 'not-allowed') {
        setErrorHint('Microphone permission denied');
      } else if (event.error !== 'no-speech' && event.error !== 'aborted') {
        setErrorHint(`Speech error: ${event.error}`);
      }
    };

    recognition.onend = () => {
      setListening(false);
    };

    recognitionRef.current = recognition;
    try {
      recognition.start();
      setListening(true);
    } catch {
      setListening(false);
      setErrorHint('Could not start microphone');
    }
  };

  const title = !isSupported
    ? 'Voice input is supported in Chrome, Edge, and Safari'
    : errorHint
      ? errorHint
      : listening
        ? 'Stop listening'
        : 'Speak your query';

  return (
    <button
      type="button"
      onClick={toggleListening}
      disabled={disabled || !isSupported}
      aria-label={listening ? 'Stop voice input' : 'Start voice input'}
      title={title}
      className={`inline-flex shrink-0 items-center justify-center rounded-md border p-2 transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
        listening
          ? 'animate-pulse border-rose-500/70 bg-rose-500/20 text-rose-300'
          : errorHint
            ? 'border-amber-500/50 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20'
            : 'border-zinc-700 bg-zinc-900/80 text-zinc-300 hover:border-indigo-500/60 hover:text-indigo-200'
      } ${className}`}
    >
      {listening ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
    </button>
  );
}

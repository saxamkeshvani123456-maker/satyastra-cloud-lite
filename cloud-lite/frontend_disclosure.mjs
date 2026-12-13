import { readFileSync, writeFileSync } from 'node:fs';

const notices = [
  ['verification/Shruti.tsx',
    'Upload or record speech to check the transcript for factual claims and scam patterns.',
    'Audio is sent to Groq for transcription in every mode. Avoid sensitive recordings.'],
  ['pages/Methodology.tsx',
    'The Python pipeline runs extraction and scam rules locally. Online fact checks send text to Gemini and queries to Tavily.',
    'Groq transcribes audio. Scam rules run on the server. Online checks send text to Gemini and queries to Tavily.'],
  ['verification/api.ts',
    "response.status===503 ?",
    "response.status===503 && tool!=='shruti' ?"],
];

for (const [path, original, disclosure] of notices) {
  const file = 'src/' + path;
  const source = readFileSync(file, 'utf8');
  if (source.split(original).length !== 2) throw new Error('Review disclosure placement in ' + file);
  writeFileSync(file, source.replace(original, disclosure));
}

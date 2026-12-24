// A few models worth starting with, for each page that needs one.
//
// Picked by hand, from what this build runs and has been checked against.
// `bytes` is what a pull downloads, read off the Hub's file sizes for the
// files the pull fetches (an image pipeline takes the fp16 weights), not the
// memory the model takes once loaded. `gated` repos need an HF token and the
// licence accepted on the model's page first.

const GB = 1e9;

export const SUGGESTED = {
  chat: [
    { repo: "Qwen/Qwen3-0.6B", bytes: 1.5 * GB, note: "Small and quick. Good for trying things out." },
    { repo: "mistralai/Ministral-3-3B-Instruct-2512", bytes: 4.7 * GB, note: "Good with European languages." },
    { repo: "Qwen/Qwen3-4B", bytes: 8.0 * GB, note: "A capable all-rounder on a laptop." },
    { repo: "Qwen/Qwen3-8B", bytes: 16.4 * GB, note: "Noticeably better answers, at about half the speed." },
    { repo: "Qwen/Qwen3-30B-A3B", bytes: 61.1 * GB, note: "A mixture of experts: fast for its size. Load it at q4 on 32 GB." },
  ],
  image: [
    { repo: "stable-diffusion-v1-5/stable-diffusion-v1-5", bytes: 2.1 * GB, note: "The smallest. 512² pictures." },
    { repo: "stabilityai/sdxl-turbo", bytes: 7.1 * GB, note: "A picture in one step. The quickest by far." },
    { repo: "stabilityai/stable-diffusion-xl-base-1.0", bytes: 7.1 * GB, note: "1024² pictures with more detail." },
    { repo: "black-forest-labs/FLUX.1-schnell", bytes: 33.7 * GB, note: "Four steps, and follows a prompt closely.", gated: true },
    { repo: "Qwen/Qwen-Image", bytes: 57.7 * GB, note: "The best at writing text into a picture." },
  ],
  video: [
    { repo: "Lightricks/LTX-2.5", bytes: 66 * GB, note: "Video with sound, from a prompt or a picture.", gated: true },
  ],
  speech: [
    { repo: "openai/whisper-tiny", bytes: 0.15 * GB, note: "Tiny and fast, for a first try." },
    { repo: "openai/whisper-small", bytes: 1.0 * GB, note: "Good enough for live transcription." },
    { repo: "NbAiLab/nb-whisper-small", bytes: 1.0 * GB, note: "Whisper small, trained further on Norwegian." },
  ],
  voice: [
    { repo: "openbmb/VoxCPM2", bytes: 5.0 * GB, note: "Reads text aloud, Norwegian included, in a voice you describe." },
  ],
};

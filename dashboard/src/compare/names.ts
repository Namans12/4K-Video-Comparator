const VIDEO_EXT = /\.(mkv|mp4|m4v|mov|avi|ts|m2ts|webm|wmv)$/i;
/** A file title with its folder, as fileTitle writes it. */
const IN_FOLDER = /^(.+\.(?:mkv|mp4|m4v|mov|avi|ts|m2ts|webm|wmv))( \(in .+\))$/i;
/** Source and format tags that can follow a hyphen ("WEB-DL", "DD-EX", "BD-Rip"); they are never a release group. */
const KNOWN_TAG = /^(dl|web|webdl|hd|hdr|hdr10|dv|uhd|sd|dvd|bd|br|cam|ts|tc|hdtv|remux|bluray|ex|ma|plus|bit|x26[45]|h26[45]|hevc|avc|aac|ac3|eac3|dts|dd|ddp|atmos|truehd|\d{3,4}p|\d+k|\d+bit)$|rip$/i;
/** Words that say what is in a file (codec, resolution, sound, subtitles), not who made it. */
const FORMAT_WORD = /^(\d|10|\d{3,4}[pi]|\d{3,4}x\d{3,4}|[48]k|\d{1,2}bits?|bits?|hi10p?|[xh]?\.?26[456]|hevc\d*|avc|av1|vp9|vc1?|mpeg\d?|xvid|divx|dd|ddp?a?\d?|dts|dtsx|x|hd|hdma|ma|e|ac|e?ac3|aac\d?|(\d+)?kbps|he|lc|flac\d?|l?pcm\d?|opus\d?|mp3|truehd\d?|atmos|dolby|digital|plus|\d{1,2}ch|stereo|mono|\d+(\.\d+)?[kmgt]b|audios?|dual|multi|dub(bed)?|subbed|e?subs?|m?subs|subtitles?)$/i;
/** Languages and their usual short forms in file names. */
const LANGUAGE_WORD = new RegExp(`^(${[
  "hindi|hin|tamil|tam|telugu|tel|malayalam|mal|kannada|kan|bengali|bangla|marathi|punjabi|gujarati|urdu|odia|assamese|bhojpuri|nepali|sinhala",
  "english|eng|en|spanish|spa|esp|castellano|latino|french|fre|fra|vff|vfq|vostfr|truefrench|german|ger|deu|italian|ita|portuguese|por|brazilian|dublado",
  "russian|rus|ukrainian|ukr|polish|pol|lektor|czech|cze|slovak|hungarian|hun|romanian|bulgarian|serbian|croatian|slovenian|greek|turkish|tur",
  "dutch|nld|flemish|swedish|swe|norwegian|danish|dan|finnish|fin|icelandic|nordic|estonian|latvian|lithuanian",
  "japanese|jpn|jap|korean|kor|chinese|chi|mandarin|cantonese|thai|tha|vietnamese|vie|indonesian|malay|filipino|tagalog",
  "arabic|ara|hebrew|heb|persian|farsi",
  "deutsch|español|espanol|français|francais|italiano|português|portugues|nederlands|svenska|norsk|dansk|suomi|polski|magyar|română|romana",
  "čeština|cestina|türkçe|turkce|русский|українська|ελληνικά|日本語|한국어|中文|العربية",
].join("|")})$`, "i");
const wordsOf = (text: string): string[] => text.split(/[^\p{L}\p{N}]+/u).filter(Boolean);
/** Only languages, codecs, resolutions or sound: true of many releases, so it names none ("Tamil", "DDP 5.1"). */
const onlyFormat = (text: string): boolean => wordsOf(text).every((w) => FORMAT_WORD.test(w) || LANGUAGE_WORD.test(w));
/** The last part of an episode range ("S03E01-E02"): it says which episodes, not who made the file. */
const EPISODE = /^(s\d{1,2})?ep?\d{1,3}$/i;
const isTag = (word: string): boolean => KNOWN_TAG.test(word) || FORMAT_WORD.test(word) || EPISODE.test(word);
/** Words that were split at their hyphen or dot are put together again: "5.1", "Blu-ray", "S03E01-E02". */
const rejoined = (label: string): string => label.replace(/\b([257]) ([01])\b/g, "$1.$2").replace(/\b(blu) (ray)\b/gi, "$1-$2")
  .replace(/\b(S\d{1,2}E\d{1,3}) (E\d{1,3})\b/gi, "$1-$2");
/** A cut through a bracket ("Tamil 5 1] ...") leaves half of it behind: then no bracket is kept. */
const wholeBrackets = (label: string): string => {
  let left = label.replace(/[^()[\]{}]/g, "");
  for (let before = ""; before !== left;) { before = left; left = left.replace(/\(\)|\[\]|\{\}/g, ""); }
  return left === "" ? label : label.replace(/[()[\]{}]/g, " ").replace(/\s+/g, " ").trim();
};
/** Words that name a version of the film, not who made the file. */
const EDITION_WORD = /^(cut|edition|version|extended|unrated|uncut|theatrical|remastered|restored|imax|repack|proper|final|special|criterion|sdr|hybrid)$/i;
/** A word as it is compared: "(2004)" is "2004" and "Director's" is "Directors". */
const plain = (word: string): string => word.toLowerCase().replace(/[()[\]{}'\u2019]/g, "");
const tokensOf = (name: string): string[] => name.split(/[\s._-]+/).filter(Boolean);

/** The short, distinguishing part of each version name, in the same order. Words every version shares are dropped
 *  ("Spider-Man Brand New Day 2160p ..."), a file keeps its type in brackets ("BYNDR (MKV)"), and a name falls back to
 *  the whole name when nothing tells it apart or it is already short. */
export function shortNames(names: string[]): string[] {
  if (names.length < 2) return [...names];
  // "Movie.mkv (in Blu-ray)" (fileTitle): the folder is put back at the end, only where two versions still read the same
  const folders = names.map((n) => IN_FOLDER.exec(n)?.[2] ?? "");
  const parsed = names.map((n) => IN_FOLDER.exec(n)?.[1] ?? n).map((full) => {
    const ext = VIDEO_EXT.exec(full)?.[1]?.toUpperCase() ?? null;
    const base = ext === null ? full : full.replace(VIDEO_EXT, "");
    return { full, ext, base, tokens: tokensOf(base) };
  });
  const withExt = (label: string, ext: string | null) => (ext !== null ? `${label} (${ext})` : label);
  // a release group is the clearest short name: "...H.265-BYNDR", "...HEVC-The.PunisheR", "...ESub - KiT", "[H.265-KiT]", "[Ben The Men]"
  const groupOf = (base: string): string | null => {
    // the second half of a hyphenated title word ("Spider-Man") has too little before it to be a group
    const trailing = /-([A-Za-z0-9]+)\s*$/.exec(base);
    if (trailing && !isTag(trailing[1]) && !/blu-ray\s*$/i.test(base) && !onlyFormat(trailing[1]) && tokensOf(base.slice(0, trailing.index)).length >= 3) return trailing[1];
    // a group of a few words, or one after a spaced hyphen, only right behind a format tag (else it may be part of the title:
    // "X-Men First Class", so a bare X or Ex is no format tag here, and as above enough words must come before it)
    const phrase = /-\s*([A-Za-z0-9]+(?:[\s._]+[A-Za-z0-9]+){0,2})\s*$/.exec(base);
    const before = phrase ? wordsOf(base.slice(0, phrase.index)).pop() ?? "" : "";
    if (phrase && !onlyFormat(phrase[1]) && !wordsOf(phrase[1]).some(isTag) && isTag(before) && !/^e?x$/i.test(before)
      && tokensOf(base.slice(0, phrase.index)).length >= 3) {
      return tokensOf(phrase[1]).join(" ");
    }
    const bracketed = [...base.matchAll(/-([A-Za-z0-9]+)\]/g)].filter((m) => !isTag(m[1]) && !onlyFormat(m[1]));
    if (bracketed.length > 0) return bracketed[bracketed.length - 1][1];
    const last = /\[([^[\]]+)\]\s*$/.exec(base);
    if (last && /[\sa-z]/.test(last[1]) && !onlyFormat(last[1])) return last[1].trim();
    // the last word in a closing bracket full of format tags: "(2160p BluRay x265 10bit HDR Tigole)"
    const inside = /\(([^()]+)\)\s*$/.exec(base);
    const said = inside ? wordsOf(inside[1]) : [];
    const maker = said[said.length - 1] ?? "";
    if (said.length >= 3 && isTag(said[said.length - 2]) && /^[A-Za-z][A-Za-z0-9]+$/.test(maker) && !isTag(maker) && !onlyFormat(maker)
      && !EDITION_WORD.test(maker)) return maker;
    // the site a release is named after, at the very start: "www.1TamilMV.fi - Movie (2025) ..."
    const site = /^\[?\s*(?:www\.)([A-Za-z0-9]{3,})\.[a-z]{2,8}\s*\]?\s*-/i.exec(base);
    if (site) return site[1];
    return null;
  };
  const groups = parsed.map((p) => groupOf(p.base));
  const groupShorts = parsed.map((p, i) => (groups[i] === null ? null : withExt(groups[i] as string, p.ext)));
  const lower = (t: string) => t.toLowerCase();
  const common = new Set(parsed[0].tokens.map(plain));
  for (const p of parsed.slice(1)) {
    const have = new Set(p.tokens.map(plain));
    for (const t of [...common]) if (!have.has(t)) common.delete(t);
  }
  // tokens that tell a version apart from the others, kept from the END of the name (release group, MULTi, container)
  const LAST = 6;
  const SHORT_ENOUGH = 40;      // a name the owner numbered ("1. Troy- 2004 Directors Cut.mkv") and that fits is shown as it is
  const shorts = parsed.map((p, i) => {
    const g = groupShorts[i];
    if (g !== null && groupShorts.filter((x) => x === g).length === 1) return g;
    if (g !== null) {
      // a release group that several versions share ("BTM"): the group plus what sets this version apart from the others in it
      const mates = parsed.filter((_, j) => groups[j] === groups[i]);
      const shared = new Set(mates[0].tokens.map(plain));
      for (const m of mates.slice(1)) {
        const have = new Set(m.tokens.map(plain));
        for (const t of [...shared]) if (!have.has(t)) shared.delete(t);
      }
      const apart = p.tokens.filter((t) => !shared.has(plain(t)) && !common.has(plain(t))).slice(-3);
      return withExt(wholeBrackets([groups[i] as string, ...apart].join(" ")), p.ext);
    }
    if (p.tokens.length < 4 || (p.full.length <= SHORT_ENOUGH && /^\d{1,2}\.\s/.test(p.full))) return p.full;
    const rest = p.tokens.filter((t) => !common.has(plain(t)) && wordsOf(t).length > 0).slice(-LAST);
    const label = rejoined(wholeBrackets(rest.join(" "))).replace(/^\(([^()]+)\)$/, "$1");      // "(Best of both)" needs no brackets
    return onlyFormat(label) ? p.full : withExt(label, p.ext);
  });
  // two versions that would read the same (capitals do not count) get their folder, else their full names, else a number
  const alike = (list: string[], i: number) => list.filter((x) => lower(x) === lower(list[i])).length > 1;
  const placed = shorts.map((s, i) => (alike(shorts, i) ? `${s}${folders[i]}` : s));
  const whole = placed.map((s, i) => (alike(placed, i) ? names[i] : s));
  return whole.map((s, i) => (alike(whole, i) ? `${s} (version ${i + 1})` : s));
}

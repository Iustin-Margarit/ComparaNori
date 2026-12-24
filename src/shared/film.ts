/** Phase 8.7: what a flythrough can be exported as. Shared by the panel, the exporter and main. */
export type FilmFormat = 'webm' | 'png';

/** Ten minutes at 60 frames per second. */
export const MAX_FILM_FRAMES = 36_000;
/** Largest single write: a 4K picture as PNG, or two seconds of video, stay well below it. */
export const MAX_FILM_WRITE_BYTES = 128 * 1024 * 1024;

/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_SODOM_API?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

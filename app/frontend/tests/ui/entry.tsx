import * as React from "react";
import { createRoot } from "react-dom/client";
import Home from "../../app/page";
export { React, createRoot, Home };
export const act = (React as any).act as (cb: () => unknown) => Promise<void>;

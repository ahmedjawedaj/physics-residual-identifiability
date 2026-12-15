import type { Metadata } from "next";
import "./styles.css";
export const metadata: Metadata = { title: "PhyScope — Physics under inspection", description: "Run and inspect the evidence behind learned physical dynamics." };
export default function RootLayout({children}:{children:React.ReactNode}) { return <html lang="en"><body>{children}</body></html>; }

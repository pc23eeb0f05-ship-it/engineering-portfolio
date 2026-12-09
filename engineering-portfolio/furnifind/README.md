# FurniFind — Furniture Discovery & Comparison Prototype

FurniFind is a client-side prototype for discovering and comparing furniture based on budget, category, style and product attributes.

## What it demonstrates

- Furniture catalogue cards with price, rating and specification details.
- Search, filter and sorting interactions.
- Wishlist and comparison-style user flows.
- Preference-based product ranking with a transparent scoring function.
- Browser-side wishlist persistence through `localStorage`.

## Important implementation note

The included version is a front-end demonstration backed by an in-page sample product catalogue. Its `fetchProducts()` function simulates an asynchronous data service; this repository copy does not include a live Amazon/Flipkart scraper, Flask API or production SQL database. Product listings and marketplace labels should therefore be treated as demonstration content, not current offers or verified listings.

## Run locally

Open `index.html` in a modern browser while connected to the internet. The page loads styling, fonts, icons and charts from public CDNs, and uses `localStorage` for the wishlist.

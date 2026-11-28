import { useRef, useState } from "react";
import "./App.css";

const API_BASE_URL = "http://127.0.0.1:5000";

const CATEGORIES = [
  {
    name: "Apparel",
    note: "Jackets, shirts, dresses",
    image: "/categories/apparel.jpg",
  },
  {
    name: "Footwear",
    note: "Sneakers, boots, sandals",
    image: "/categories/footwear.jpg",
  },
  {
    name: "Accessories",
    note: "Bags, watches, belts",
    image: "/categories/accessories.jpg",
  },
  {
    name: "Personal Care",
    note: "Skin, hair, fragrance",
    image: "/categories/personal-care.jpg",
  },
];

const COLORS = [
  { name: "Black", hex: "#111111" },
  { name: "White", hex: "#ffffff" },
  { name: "Blue", hex: "#2f4a8a" },
  { name: "Red", hex: "#b5302a" },
  { name: "Green", hex: "#3c6b4f" },
  { name: "Brown", hex: "#7a5636" },
];

const IDEAS = [
  "Black leather jacket, casual, under ₹3000",
  "White sneakers for everyday wear",
  "Blue linen shirt for summer",
];

const STEPS = [
  {
    title: "We spot the clothing",
    text: "The garment in your photo is found and separated from the background, so only that piece is searched.",
    tech: "YOLO + MobileSAM",
  },
  {
    title: "We read the look",
    text: "Your photo and your words are turned into one description that can be compared with the catalog.",
    tech: "CLIP embeddings",
  },
  {
    title: "We match the catalog",
    text: "Every product is compared to that description and the closest ones come first.",
    tech: "FAISS search",
  },
];

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [caption, setCaption] = useState("");
  const [category, setCategory] = useState("");
  const [color, setColor] = useState("");
  const [maxPrice, setMaxPrice] = useState("");

  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");
  const [dragging, setDragging] = useState(false);
  const [results, setResults] = useState([]);
  const [searched, setSearched] = useState(false);

  const fileInput = useRef(null);

  const handleImage = (file) => {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setMessage("That file isn't an image. Please choose a JPG or PNG.");
      return;
    }

    if (preview) URL.revokeObjectURL(preview);

    setImage(file);
    setPreview(URL.createObjectURL(file));
    setMessage("");
  };

  const removeImage = () => {
    if (preview) URL.revokeObjectURL(preview);

    setImage(null);
    setPreview(null);

    if (fileInput.current) {
      fileInput.current.value = "";
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    handleImage(event.dataTransfer.files[0]);
  };

  const pickCategory = (name) => {
    setCategory(name);
    document.getElementById("search")?.scrollIntoView({
      behavior: "smooth",
    });
  };

  // Connect React frontend to Flask recommendation API
  const handleSearch = async () => {
    if (!image && !caption.trim()) {
      setMessage("Add a photo or a short description to start.");
      return;
    }

    setLoading(true);
    setMessage("");
    setResults([]);
    setSearched(false);

    try {
      const formData = new FormData();

      if (image) {
        formData.append("image", image);
      }

      if (caption.trim()) {
        formData.append("caption", caption.trim());
      }

      if (category) {
        formData.append("category", category);
      }

      if (color) {
        formData.append("color", color);
      }

      formData.append("top_k", "5");
      formData.append("image_weight", "0.7");
      formData.append("text_weight", "0.3");

      const response = await fetch(`${API_BASE_URL}/api/recommend`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Something went wrong.");
      }

      const recommendations = data.recommendations || [];

      setResults(recommendations);
      setSearched(true);

      if (recommendations.length === 0) {
        setMessage("No matching products found. Try changing your filters.");
      } else {
        setMessage(
          `Found ${data.total_results ?? recommendations.length} matching products.`,
        );
      }
    } catch (error) {
      console.error("Recommendation error:", error);

      setMessage(
        error.message || "Unable to connect to the recommendation server.",
      );
    } finally {
      setLoading(false);
    }
  };

  const clearFilters = () => {
    setCategory("");
    setColor("");
    setMaxPrice("");
  };

  const hasFilters = category || color || maxPrice;

  return (
    <div className="app">
      <div className="announce">
        Search with a photo, a description, or both. No sign-up needed.
      </div>

      <header className="navbar">
        <nav className="nav-links" aria-label="Main">
          <a href="#shop">Categories</a>
          <a href="#search">Search</a>
          <a href="#how-it-works">How it works</a>
        </nav>

        <a className="brand" href="#">
          STYLEFINDER
        </a>

        <a className="nav-cta" href="#search">
          Upload a photo
        </a>
      </header>

      <main>
        {/* HERO SECTION */}
        <section className="hero">
          <div className="hero-text">
            <p className="hero-kicker">Visual fashion search</p>

            <h1>Saw something you love? Find it.</h1>

            <p className="hero-sub">
              Upload a photo of any outfit and we'll show you similar pieces
              from our catalog. Prefer words? Describe the look instead.
            </p>

            <div className="hero-actions">
              <a className="btn btn-solid" href="#search">
                Search with a photo
              </a>

              <a className="btn btn-line" href="#search">
                Describe a look
              </a>
            </div>
          </div>

          <div
            className="hero-image"
            role="img"
            aria-label="Editorial fashion campaign"
          />
        </section>

        {/* CATEGORY SECTION */}
        <section className="shop" id="shop">
          <div className="section-head">
            <h2>Shop by category</h2>
            <p>Pick one to start your search.</p>
          </div>

          <div className="category-grid">
            {CATEGORIES.map((item) => (
              <button
                type="button"
                key={item.name}
                className={`category-tile ${
                  category === item.name ? "active" : ""
                }`}
                style={{ "--img": `url(${item.image})` }}
                onClick={() => pickCategory(item.name)}
              >
                <span className="tile-title">{item.name}</span>
                <span className="tile-note">{item.note}</span>
              </button>
            ))}
          </div>
        </section>

        {/* SEARCH SECTION */}
        <section className="search-section" id="search">
          <div className="section-head">
            <h2>Start your search</h2>
            <p>Use a photo, a description, or both for the best matches.</p>
          </div>

          <div className="search-layout">
            <div className="search-inputs">
              {/* IMAGE UPLOAD */}
              <label
                className={`upload-area ${
                  preview ? "has-image" : ""
                } ${dragging ? "is-dragging" : ""}`}
                onDragOver={(event) => {
                  event.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
              >
                {preview ? (
                  <>
                    <img
                      src={preview}
                      alt="Your uploaded outfit"
                      className="image-preview"
                    />

                    <span className="change-image">Replace photo</span>
                  </>
                ) : (
                  <div className="upload-placeholder">
                    <span className="upload-icon" aria-hidden="true">
                      +
                    </span>

                    <strong>Add a photo</strong>

                    <span>Drag it here or click to browse. JPG or PNG.</span>
                  </div>
                )}

                <input
                  ref={fileInput}
                  type="file"
                  accept="image/png,image/jpeg"
                  className="visually-hidden"
                  onChange={(event) => handleImage(event.target.files[0])}
                />
              </label>

              {preview && (
                <button
                  type="button"
                  className="text-button danger"
                  onClick={removeImage}
                >
                  Remove photo
                </button>
              )}

              {/* CAPTION INPUT */}
              <div className="caption-field">
                <label htmlFor="caption">Describe the look</label>

                <textarea
                  id="caption"
                  value={caption}
                  onChange={(event) => setCaption(event.target.value)}
                  placeholder="Black leather jacket, casual look, under ₹3000"
                  rows="3"
                />

                <div className="ideas">
                  {IDEAS.map((idea) => (
                    <button
                      type="button"
                      key={idea}
                      onClick={() => setCaption(idea)}
                    >
                      {idea}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* FILTERS */}
            <aside className="filters" aria-label="Filters">
              <h3>Filters</h3>

              <fieldset className="filter-field">
                <legend>Category</legend>

                <div className="chip-group">
                  {CATEGORIES.map((item) => (
                    <button
                      type="button"
                      key={item.name}
                      className={`chip ${
                        category === item.name ? "active" : ""
                      }`}
                      aria-pressed={category === item.name}
                      onClick={() =>
                        setCategory(category === item.name ? "" : item.name)
                      }
                    >
                      {item.name}
                    </button>
                  ))}
                </div>
              </fieldset>

              <fieldset className="filter-field">
                <legend>Color{color ? `: ${color}` : ""}</legend>

                <div className="swatch-group">
                  {COLORS.map((item) => (
                    <button
                      type="button"
                      key={item.name}
                      className={`swatch ${
                        color === item.name ? "active" : ""
                      }`}
                      aria-pressed={color === item.name}
                      aria-label={item.name}
                      title={item.name}
                      style={{ "--swatch": item.hex }}
                      onClick={() =>
                        setColor(color === item.name ? "" : item.name)
                      }
                    />
                  ))}
                </div>
              </fieldset>

              {/* PRICE FILTER - NOT YET CONNECTED */}
              <div className="filter-field">
                <label htmlFor="price">Maximum price</label>

                <div className="price-input">
                  <span>₹</span>

                  <input
                    id="price"
                    type="number"
                    min="0"
                    value={maxPrice}
                    onChange={(event) => setMaxPrice(event.target.value)}
                    placeholder="3000"
                  />
                </div>

                <small>
                  Price filtering is not active yet because prices are not
                  available in the current catalog.
                </small>
              </div>

              <button
                type="button"
                className="btn btn-solid btn-full"
                onClick={handleSearch}
                disabled={loading}
              >
                {loading ? "Searching…" : "Find my style"}
              </button>

              {hasFilters && (
                <button
                  type="button"
                  className="text-button center"
                  onClick={clearFilters}
                >
                  Clear filters
                </button>
              )}
            </aside>
          </div>

          {/* API STATUS MESSAGE */}
          {message && (
            <div className="status-message" role="status">
              {message}
            </div>
          )}

          {/* RECOMMENDATION RESULTS */}
          <div className="results">
            <div className="results-head">
              <h3>Your matches</h3>
              <span>{results.length} items</span>
            </div>

            {/* LOADING SKELETON */}
            {loading && (
              <div className="results-grid">
                {[0, 1, 2, 3].map((i) => (
                  <div className="product" key={i}>
                    <div className="product-image skeleton" />
                    <span className="line long" />
                    <span className="line short" />
                  </div>
                ))}
              </div>
            )}

            {/* ACTUAL PRODUCT RESULTS */}
            {!loading && results.length > 0 && (
              <div className="results-grid">
                {results.map((product) => (
                  <article className="product-card" key={product.id}>
                    <div className="product-card-image">
                      <img
                        src={`${API_BASE_URL}${product.image_url}`}
                        alt={product.name}
                        loading="lazy"
                      />
                    </div>

                    <div className="product-card-info">
                      <span className="product-category">
                        {product.category} / {product.article_type}
                      </span>

                      <h4>{product.name}</h4>

                      <div className="product-details">
                        <span>{product.color}</span>
                        <span>{product.gender}</span>
                      </div>

                      <div className="product-similarity">
                        Similarity: {(product.similarity * 100).toFixed(1)}%
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            )}

            {/* EMPTY RESULTS */}
            {!loading && searched && results.length === 0 && (
              <p className="empty-results">
                No products found. Try another description or remove some
                filters.
              </p>
            )}
          </div>
        </section>

        {/* HOW IT WORKS */}
        <section className="how-section" id="how-it-works">
          <div className="section-head">
            <h2>How it works</h2>
            <p>Every search goes through three steps.</p>
          </div>

          <ol className="steps">
            {STEPS.map((step, index) => (
              <li className="step" key={step.title}>
                <span className="step-index">0{index + 1}</span>

                <h3>{step.title}</h3>
                <p>{step.text}</p>

                <span className="step-tech">{step.tech}</span>
              </li>
            ))}
          </ol>
        </section>
      </main>

      {/* FOOTER */}
      <footer>
        <a className="brand" href="#">
          STYLEFINDER
        </a>

        <p>Built with computer vision and multimodal AI.</p>
      </footer>
    </div>
  );
}

export default App;

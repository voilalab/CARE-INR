(() => {
  const page = document.querySelector("#care-project");
  if (!page) return;

  const controls = page.querySelector(".care-controls");
  const figure = page.querySelector("#care-sample");
  const scene = figure.querySelector(".care-scene");
  const thumbnail = scene.querySelector("img");
  const marker = scene.querySelector(".care-box");
  const crops = figure.querySelectorAll("[data-crop]");
  const caption = figure.querySelector("figcaption");
  const directory = new URL(".", thumbnail.src);

  function showSample(input) {
    const { sample, detail, grid, box, scene: sceneDescription } = input.dataset;
    const [width, height] = grid.split(" ").map(Number);
    const [x0, y0, x1, y1] = box.split(" ").map(Number);
    const imageUrl = role => new URL(input.value + "-" + role + ".webp", directory).href;

    thumbnail.src = imageUrl("scene");
    thumbnail.alt = sceneDescription;
    thumbnail.width = width;
    thumbnail.height = height;
    scene.style.width = Math.min(100, 100 * width / height) + "%";
    marker.style.left = 100 * x0 / width + "%";
    marker.style.top = 100 * y0 / height + "%";
    marker.style.width = 100 * (x1 - x0) / width + "%";
    marker.style.height = 100 * (y1 - y0) / height + "%";

    for (const image of crops) {
      image.src = imageUrl(image.dataset.crop);
      image.width = x1 - x0;
      image.height = y1 - y0;
      const label = image.closest(".care-shot").querySelector("span").textContent;
      image.alt = label + " crop. " + detail;
    }
    caption.querySelector("strong").textContent = sample;
    const size = (x1 - x0) + " × " + (y1 - y0) + " pixel crop.";
    caption.querySelector("span").textContent = [size, detail, input.dataset.window].filter(Boolean).join(" ");
  }

  controls.addEventListener("change", event => {
    if (event.target.matches("input:checked")) showSample(event.target);
  });
  const selected = controls.querySelector("input:checked");
  if (selected) showSample(selected);
  controls.hidden = false;
})();

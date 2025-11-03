import { GoogleGenAI, Modality, Type } from "@google/genai";
import { DeckSpec, Quantities, DetailedMaterialItem } from "../types";
import { withRetry } from "../helpers";
import { 
    MARKUP_FACTOR, MATERIAL_COST_MAP, RAILING_COST_MAP, 
    ROOF_COST_PER_SQFT, SKIRTING_COSTS_PER_LNFT 
} from '../constants';

// Read GEMINI_API_KEY first (matches vite define and .env.local). Fall back to API_KEY for compatibility.
const API_KEY = process.env.GEMINI_API_KEY || process.env.API_KEY;

if (!API_KEY) {
  throw new Error("GEMINI_API_KEY environment variable not set");
}

const ai = new GoogleGenAI({ apiKey: API_KEY });

/**
 * Suggests a placement for the deck based on a backyard image.
 */
export const suggestDeckPlacement = async (imageData: string): Promise<string> => {
    const placementPrompt = `Analyze the provided backyard image of a house and suggest the most natural, functional, and aesthetically pleasing location for a new rectangular deck, typically attached to the house. Describe the placement using common terms like 'centered behind the house,' 'to the left of the main entrance,' 'adjacent to the sliding glass door,' 'in the far right corner,' or 'spanning between the two windows.' Be concise and specific.`;

    const model = 'gemini-2.5-flash';

    const fn = async () => {
        const response = await ai.models.generateContent({
            model,
            contents: {
                parts: [
                    { text: placementPrompt },
                    { inlineData: { mimeType: "image/jpeg", data: imageData } }
                ]
            }
        });
        return response.text.trim();
    };

    return withRetry(fn);
};

/**
 * Generates a photorealistic visualization of the deck using a high-quality image model.
 */
export const generateVisualization = async (imageData: string, spec: DeckSpec): Promise<string> => {
    const { 
        numLevels, dimensionsL1, dimensionsL2, dimensionsL3, material, fasciaStyle, complexity, 
        viewpointAngle, deckPlacement, numStairRuns, stairType, stairWidth, stepsPerRun,
        deckingDirection, railingStyle, hasBorder, 
        borderColor, skirtingStyle, roofType, hasPostLights, hasStairLights, hasPerimeterLights 
    } = spec;

    const deckMaterialName = material.includes('Trex') || material.includes('TimberTech') || material.includes('Fiberon') || material.includes('Deckorators')
        ? material : `${material} (Natural Wood Tone)`;
    
    const fasciaName = fasciaStyle === 'None' ? 'matching rim board' : fasciaStyle;

    let userPrompt = `Visualize a finished deck on the image provided. The deck must have **${numLevels} levels**. Level 1 is ${dimensionsL1.length}x${dimensionsL1.width} feet and is raised ${dimensionsL1.height} feet off the ground.`;

    if (numLevels >= 2 && dimensionsL2.length > 0 && dimensionsL2.width > 0) {
        userPrompt += ` Level 2 is ${dimensionsL2.length}x${dimensionsL2.width} feet, stepping down gracefully from Level 1.`;
    }
    if (numLevels === 3 && dimensionsL3.length > 0 && dimensionsL3.width > 0) {
        userPrompt += ` Level 3 is ${dimensionsL3.length}x${dimensionsL3.width} feet, stepping down from Level 2.`;
    }
    
    userPrompt += ` Use the specific decking material **${deckMaterialName}** with a **${fasciaName}** fascia trim. The design detailing should be ${complexity.toLowerCase()}.`;

    let viewInstruction = '';
    switch (viewpointAngle) {
        case 'Elevated/Drone View': viewInstruction = 'Show the scene from a high, slightly elevated drone-like perspective, looking down at the deck.'; break;
        case 'Ground-Level Up-Shot': viewInstruction = 'Show the scene from a very low, ground-level perspective looking up towards the deck.'; break;
        case 'Wide Angle': viewInstruction = 'Show the scene using a wide-angle lens, maximizing the view of the entire deck and backyard.'; break;
        default: viewInstruction = 'Show the scene from a standard, eye-level perspective.'; break;
    }
    userPrompt += ` ${viewInstruction}`;

    if (deckPlacement && deckPlacement.trim() !== '') {
        userPrompt += ` The deck MUST be positioned and integrated **${deckPlacement.trim()}** relative to the house.`;
    }

    if (numStairRuns > 0) {
        userPrompt += ` Include **${numStairRuns} set(s) of stairs**. Each stair run has a **${stairType.toLowerCase()}** configuration, is **${stairWidth} feet wide**, and descends for about **${stepsPerRun} steps** for easy access from the lowest level to the yard.`;
    }

    if (deckingDirection === 'Parallel to House') userPrompt += ` The decking planks MUST run **parallel** to the house/structure the deck is attached to.`;
    else if (deckingDirection === 'Perpendicular to House') userPrompt += ` The decking planks MUST run **perpendicular** to the house/structure the deck is attached to.`;
    else userPrompt += ` The decking planks MUST run on a **45-degree diagonal** angle across the deck surface.`;
    
    if (railingStyle !== 'None') {
        userPrompt += ` It must feature a **${railingStyle.toLowerCase()}** railing system.`;
        if (numStairRuns > 0) userPrompt += ` Ensure there is a clear **opening in the railing** where the stairs meet the deck for access.`;
    } else {
        userPrompt += ` The deck should have no railing.`;
    }

    if (hasBorder) userPrompt += ` The decking should have a distinct border or picture frame around its perimeter using the color **${borderColor}**.`;
    if (skirtingStyle !== 'None') userPrompt += ` The under-deck area (beneath the lowest level) must be finished with **${skirtingStyle.toLowerCase()}** skirting.`;
    if (roofType !== 'None') userPrompt += ` Above the main deck (Level 1), include a ${roofType.toLowerCase()} structure.`;
    
    if (hasPostLights) userPrompt += ` Include subtle, modern **post cap lighting** on all main posts, integrated with the **${railingStyle}** railing system.`;
    if (hasStairLights && numStairRuns > 0) userPrompt += ` Include integrated **stair tread lighting** for safety and ambiance on the stairs.`;
    if (hasPerimeterLights) userPrompt += ` Show **subtle LED perimeter lighting** integrated beneath the railing or deck edge creating a glow.`;
    
    userPrompt += ` Make the visualization hyper-realistic, like a photograph taken at twilight or dusk to highlight the lighting, and perfectly integrated into the backyard environment. The final image should be of professional architectural quality.`;

    const model = 'imagen-4.0-generate-001';

    const fn = async () => {
        const response = await ai.models.generateImages({
            model,
            prompt: userPrompt,
            config: {
                numberOfImages: 1,
                aspectRatio: '16:9',
                baseImage: {
                    mimeType: "image/jpeg",
                    data: imageData
                }
            }
        });

        if (response.generatedImages && response.generatedImages.length > 0) {
            return response.generatedImages[0].image.imageBytes;
        }
        throw new Error("API response did not contain an image.");
    };

    return withRetry(fn);
};


/**
 * Generates a blueprint-style image of the deck structure.
 */
export const generateBlueprint = async (spec: DeckSpec): Promise<string> => {
    const prompt = `
        Create a technical blueprint-style schematic for a deck with the following specifications: ${JSON.stringify(spec, null, 2)}.
        The image MUST include a top-down view showing the overall layout, joist and beam placement, and post locations.
        Also include a simple isometric or front-elevation view to show the different levels and stairs.
        Use classic blueprint styling: white lines and text on a blue background.
        Annotate key dimensions (length, width) for all levels and the stair width.
        Clearly label 'Posts', 'Beams', 'Joists', 'Stairs', and 'Decking Direction'.
        Do not include the house or backyard, focus only on the deck structure itself.
    `;

    const model = 'gemini-2.5-flash-image';

    const fn = async () => {
        const response = await ai.models.generateContent({
            model,
            contents: { parts: [{ text: prompt }] },
            config: {
                responseModalities: [Modality.IMAGE]
            }
        });

        for (const part of response.candidates[0].content.parts) {
            if (part.inlineData) {
                return part.inlineData.data;
            }
        }
        throw new Error("API response did not contain a blueprint image.");
    };

    return withRetry(fn);
};


/**
 * Generates a detailed Bill of Materials (BOM).
 */
export const generateDetailedBOM = async (spec: DeckSpec, quantities: Quantities): Promise<DetailedMaterialItem[]> => {
    const prompt = `
        You are an expert deck builder and material estimator. Based on the following deck specifications and high-level quantities, generate a detailed bill of materials suitable for placing an order at a lumber yard.
        Categorize items logically by setting the 'notes' field to 'Structure', 'Decking', 'Railing', or 'Hardware'.
        Provide specific quantities and common lumber sizes (e.g., '2x10x16' boards), not just total linear feet.
        Be thorough and account for typical construction needs and waste.
        
        Specifications: ${JSON.stringify(spec, null, 2)}
        High-level Quantities: ${JSON.stringify(quantities, null, 2)}
    `;

    const model = 'gemini-2.5-pro';

    const fn = async () => {
        const response = await ai.models.generateContent({
            model,
            contents: prompt,
            config: {
                responseMimeType: "application/json",
                responseSchema: {
                    type: Type.ARRAY,
                    items: {
                        type: Type.OBJECT,
                        properties: {
                            item: { type: Type.STRING, description: "Name of the material, including dimensions if applicable (e.g., '2x10 Pressure-Treated Lumber, 16ft')." },
                            quantity: { type: Type.STRING, description: "The number of units to order (e.g., '42 boards', '5 boxes', '1 kit')." },
                            notes: { type: Type.STRING, description: "Category for the item (e.g., 'Structure', 'Decking', 'Railing', 'Hardware')." },
                        },
                        required: ["item", "quantity", "notes"]
                    }
                }
            }
        });

        let jsonStr = response.text.trim();
        return JSON.parse(jsonStr);
    };

    return withRetry(fn);
};


/**
 * Generates a persuasive customer-facing quote.
 */
export const generateCustomerQuote = async (spec: DeckSpec, quantities: Quantities, customerPrice: number): Promise<string> => {
    const {
        numLevels, dimensionsL1, dimensionsL2, dimensionsL3, numStairRuns, material, railingStyle,
        fasciaStyle, skirtingStyle, deckingDirection, roofType, complexity, hasBorder, borderColor,
        hasPostLights, hasStairLights, hasPerimeterLights, stairType
    } = spec;

    let levelDetails = `
        Level 1 (Main): ${dimensionsL1.length}ft L x ${dimensionsL1.width}ft W, ${dimensionsL1.height}ft high off the ground.
    `;
    if (numLevels >= 2) levelDetails += `
            Level 2: ${dimensionsL2.length}ft L x ${dimensionsL2.width}ft W.`;
    if (numLevels === 3) levelDetails += `
            Level 3: ${dimensionsL3.length}ft L x ${dimensionsL3.width}ft W.`;

    let proposalText = `
        **Project Details:**
        - **Levels:** ${numLevels}.
        - Level Dimensions:
            ${levelDetails}
        - Total Deck Area: ${quantities.totalArea} sq ft.
        - **Stair Runs:** ${numStairRuns}, with a ${stairType} configuration.
        - Decking Material: ${material}.
        - Railing: ${railingStyle}.
        - Fascia: ${fasciaStyle}.
        - Skirting: ${skirtingStyle}.
        - Decking Pattern: ${deckingDirection}.
        - Roof/Cover: ${roofType}.
        - Complexity/Features: ${complexity} design, ${hasBorder ? `including a ${borderColor} picture frame border.` : 'no picture frame border.'}
        - Lighting: ${hasPostLights ? 'Post Cap Lights, ' : ''} ${hasStairLights ? 'Stair Tread Lights, ' : ''} ${hasPerimeterLights ? 'Perimeter Glow Lighting.' : 'No special lighting.'}
    `;

    const quotePrompt = `
        You are a professional deck sales consultant. Write a persuasive, enthusiastic, and professional customer-facing project summary and proposal for a new deck installation based on the following specifications.
        
        ${proposalText}

        **Required Output Format:**
        1. **Opening Statement:** A single, exciting sentence.
        2. **Section 1: The Design & Materials:** Describe the visual appeal, the durability of the selected materials, and highlight the **${numLevels}-level design** and the specific dimensions for each level, emphasizing the superior access provided by the **${numStairRuns} sets of ${stairType} stairs**.
        3. **Section 2: Premium Features:** Detail the safety and aesthetic benefits of the railing, fascia, border, lighting, and skirting options chosen.
        4. **Conclusion/Call to Action:** A strong closing statement inviting the customer to proceed.
        5. **Total Investment:** State the final estimated customer price as **Total Project Investment: $${customerPrice.toLocaleString()}**.

        Ensure the tone is positive, focused on customer value, and avoids technical jargon like 'internal cost' or 'markup'.
    `;
    
    const model = 'gemini-2.5-flash';

    const fn = async () => {
        const response = await ai.models.generateContent({
            model,
            contents: quotePrompt,
            config: {
                systemInstruction: "You are a friendly, enthusiastic, and highly professional deck sales consultant. Your output must be a persuasive proposal written for a homeowner."
            }
        });
        return response.text.trim();
    };

    return withRetry(fn);
};

/**
 * Parses natural language to generate structured deck specifications.
 */
export const generateSpecsFromText = async (text: string): Promise<Partial<DeckSpec>> => {
    const model = 'gemini-2.5-flash';

    const prompt = `
        Parse the user's deck description and extract the specifications into the provided JSON schema.
        
        User Description: "${text}"

        Available Options (choose the closest match, case-insensitive):
        - Materials: ${Object.keys(MATERIAL_COST_MAP).join(', ')}
        - Railing Styles: ${Object.keys(RAILING_COST_MAP).join(', ')}
        - Roof Types: ${Object.keys(ROOF_COST_PER_SQFT).join(', ')}
        - Skirting Styles: ${Object.keys(SKIRTING_COSTS_PER_LNFT).join(', ')}
        - Stair Types: Straight, L-Shaped, U-Shaped

        Analyze the text for dimensions, levels, materials, features like borders or lights, and railing types.
        - If a size is mentioned like "16x12", assume it's length x width.
        - If multiple levels are mentioned, assign the dimensions to dimensionsL1, dimensionsL2, etc.
        - If features like "lights" or "border" are mentioned, set the boolean flags to true.
        - Set numLevels based on the number of dimensions provided.
    `;
    
    const fn = async () => {
        const response = await ai.models.generateContent({
            model,
            contents: prompt,
            config: {
                responseMimeType: "application/json",
                responseSchema: {
                    type: Type.OBJECT,
                    properties: {
                        numLevels: { type: Type.INTEGER, description: "The total number of levels, from 1 to 3." },
                        dimensionsL1: { 
                            type: Type.OBJECT, 
                            properties: {
                                length: { type: Type.NUMBER },
                                width: { type: Type.NUMBER },
                                height: { type: Type.NUMBER, description: "Height off the ground in feet, often mentioned for the main level." }
                            }
                        },
                         dimensionsL2: { 
                            type: Type.OBJECT, 
                            properties: {
                                length: { type: Type.NUMBER },
                                width: { type: Type.NUMBER },
                            }
                        },
                         dimensionsL3: { 
                            type: Type.OBJECT, 
                            properties: {
                                length: { type: Type.NUMBER },
                                width: { type: Type.NUMBER },
                            }
                        },
                        stairType: { type: Type.STRING, description: "The configuration of the stairs. Must be one of 'Straight', 'L-Shaped', 'U-Shaped'." },
                        material: { type: Type.STRING, description: "The main decking material and color. Must be one of the provided options." },
                        railingStyle: { type: Type.STRING, description: "The style of the railing. Must be one of the provided options." },
                        hasBorder: { type: Type.BOOLEAN, description: "True if a 'picture frame' or 'border' is mentioned." },
                        borderColor: { type: Type.STRING, description: "The color of the border, if mentioned. Should be a valid material color." },
                        roofType: { type: Type.STRING, description: "The type of roof or cover. Must be one of the provided options." },
                        skirtingStyle: { type: Type.STRING, description: "The style of under-deck skirting. Must be one of the provided options." },
                        hasPostLights: { type: Type.BOOLEAN, description: "True if 'post lights' or 'cap lights' are mentioned." },
                        hasStairLights: { type: Type.BOOLEAN, description: "True if 'stair lights' are mentioned." },
                        hasPerimeterLights: { type: Type.BOOLEAN, description: "True if 'perimeter lights' or 'under-rail lights' are mentioned." },
                    },
                }
            }
        });
        
        let jsonStr = response.text.trim();
        return JSON.parse(jsonStr);
    };

    return withRetry(fn);
};

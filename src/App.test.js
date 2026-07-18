import { render, screen } from '@testing-library/react';
import App from './App';

// The real components call out to the Google Maps script, which never loads
// in a jsdom test environment, so they're stubbed out to their children/null.
jest.mock('@react-google-maps/api', () => ({
  LoadScript: ({ children }) => children,
  GoogleMap: ({ children }) => children,
  Autocomplete: ({ children }) => children,
  DirectionsService: () => null,
  DirectionsRenderer: () => null,
}));

beforeEach(() => {
  global.fetch = jest.fn(() => Promise.resolve({ json: () => Promise.resolve([]) }));
});

test('renders the SafeRoute heading', () => {
  render(<App />);
  const heading = screen.getByText(/SafeRoute/i);
  expect(heading).toBeInTheDocument();
});

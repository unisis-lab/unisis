/**
 * Toolbar Component
 * Main application toolbar with menus
 */

export interface MenuItem {
  label: string;
  action: string;
  shortcut?: string;
  divider?: boolean;
}

export interface MenuConfig {
  id: string;
  label: string;
  items: MenuItem[];
}

export class Toolbar {
  private container: HTMLElement;
  private menus: MenuConfig[] = [];

  constructor(container: HTMLElement, menus: MenuConfig[]) {
    this.container = container;
    this.menus = menus;
    this.render();
    this.attachEvents();
  }

  private render(): void {
    const toolbarLeft = document.createElement('div');
    toolbarLeft.className = 'toolbar-left';

    this.menus.forEach(menu => {
      const menuComponent = new Menu(menu);
      toolbarLeft.appendChild(menuComponent.getElement());
    });

    const toolbarCenter = document.createElement('div');
    toolbarCenter.className = 'toolbar-center';
    const title = document.createElement('span');
    title.className = 'editor-title';
    title.textContent = 'Unisis Editor';
    toolbarCenter.appendChild(title);

    const toolbarRight = document.createElement('div');
    toolbarRight.className = 'toolbar-right';
    const settingsBtn = document.createElement('button');
    settingsBtn.className = 'toolbar-btn';
    settingsBtn.id = 'btn-settings';
    settingsBtn.textContent = 'Settings';
    toolbarRight.appendChild(settingsBtn);

    this.container.appendChild(toolbarLeft);
    this.container.appendChild(toolbarCenter);
    this.container.appendChild(toolbarRight);
  }

  private attachEvents(): void {
    document.getElementById('btn-settings')?.addEventListener('click', () => {
      console.log('Settings menu');
    });
  }
}

/**
 * Menu Component
 * Dropdown menu implementation
 */
export class Menu {
  private config: MenuConfig;
  private element: HTMLElement;
  private dropdown!: HTMLElement;

  constructor(config: MenuConfig) {
    this.config = config;
    this.element = this.createMenuElement();
    this.attachEvents();
  }

  private createMenuElement(): HTMLElement {
    const menuItem = document.createElement('div');
    menuItem.className = 'menu-item';

    const button = document.createElement('button');
    button.className = 'toolbar-btn';
    button.id = `btn-${this.config.id}`;
    button.textContent = this.config.label;

    const dropdown = document.createElement('div');
    dropdown.className = 'dropdown-menu';
    dropdown.id = `menu-${this.config.id}`;
    this.dropdown = dropdown;

    this.config.items.forEach(item => {
      if (item.divider) {
        const divider = document.createElement('div');
        divider.className = 'menu-divider';
        this.dropdown.appendChild(divider);
      } else {
        const menuItemElement = document.createElement('div');
        menuItemElement.className = 'menu-item';
        menuItemElement.setAttribute('data-action', item.action);
        menuItemElement.textContent = item.label;

        if (item.shortcut) {
          const shortcut = document.createElement('span');
          shortcut.className = 'shortcut';
          shortcut.textContent = item.shortcut;
          menuItemElement.appendChild(shortcut);
        }

        this.dropdown.appendChild(menuItemElement);
      }
    });

    menuItem.appendChild(button);
    menuItem.appendChild(this.dropdown);

    return menuItem;
  }

  private attachEvents(): void {
    // Mouse enter
    this.element.addEventListener('mouseenter', () => {
      this.closeAllMenus();
      this.element.classList.add('active');
    });

    // Mouse leave
    this.element.addEventListener('mouseleave', (e) => {
      const relatedTarget = e.relatedTarget as HTMLElement;
      if (!relatedTarget || !this.element.contains(relatedTarget)) {
        setTimeout(() => {
          if (!this.element.matches(':hover') && !this.dropdown.matches(':hover')) {
            this.element.classList.remove('active');
          }
        }, 100);
      }
    });

    // Dropdown menu events
    this.dropdown.addEventListener('mouseenter', () => {
      this.element.classList.add('active');
    });

    this.dropdown.addEventListener('mouseleave', () => {
      this.element.classList.remove('active');
    });

    // Menu item clicks
    this.dropdown.querySelectorAll('.menu-item[data-action]').forEach(item => {
      item.addEventListener('click', (e) => {
        const action = (e.currentTarget as HTMLElement).getAttribute('data-action');
        if (action && !(e.currentTarget as HTMLElement).classList.contains('disabled')) {
          this.handleMenuAction(action);
          this.closeAllMenus();
        }
      });
    });
  }

  private closeAllMenus(): void {
    document.querySelectorAll('.menu-item.active').forEach(item => {
      item.classList.remove('active');
    });
  }

  private handleMenuAction(action: string): void {
    const event = new CustomEvent('menu-action', { detail: { action } });
    document.dispatchEvent(event);
  }

  public getElement(): HTMLElement {
    return this.element;
  }
}
